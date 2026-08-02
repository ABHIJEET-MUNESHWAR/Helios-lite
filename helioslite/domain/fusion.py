"""Combining ranked lists, and reranking the result.

Fusion
------
BM25 scores are unbounded and corpus-dependent; cosine similarities live in
[-1, 1]. Adding or averaging them directly is meaningless — the resulting
weight of each retriever depends on the corpus, silently, and shifts as the
index grows.

**Reciprocal rank fusion** avoids this entirely by discarding the scores and
using only the ranks::

    RRF(d) = Σ_r  w_r / (k + rank_r(d))

It needs no score normalisation, no per-corpus calibration, and no training
data. Its weakness is that it throws away magnitude: a document that BM25
scored at 40 and one it scored at 4 fuse identically if they are adjacent in
rank. For that reason a normalised-score fusion is also provided, and the
default pipeline uses RRF because robustness beats peak precision when the
corpus changes daily.

``k = 60`` is the value from the original Cormack et al. paper; it flattens the
difference between ranks 1 and 2 enough that a single retriever cannot dominate
on confidence alone.

Reranking
---------
The reranker is a feature-based scorer, not a cross-encoder model. Its features
are the ones that actually separate good code evidence from bad: exact
identifier overlap with the query, symbol-name match, path relevance, structural
completeness, and penalties for generated or vendored code. Every feature is
inspectable and its weight is a named constant, which means a bad ranking can
be explained and fixed rather than retrained and hoped over.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .analyzer import DEFAULT_ANALYZER, Analyzer
from .documents import Chunk, RankedList, ScoredChunk
from .errors import ValidationError

__all__ = [
    "FusionWeights",
    "reciprocal_rank_fusion",
    "normalised_score_fusion",
    "RerankWeights",
    "Reranker",
    "maximal_marginal_relevance",
]


@dataclass(frozen=True, slots=True)
class FusionWeights:
    """Per-retriever weights, defaulting to 1.0 for anything unnamed.

    Lexical is weighted slightly above semantic by default because in code
    search an exact identifier match is almost always the right answer, and the
    hashing embedder shipped here is the weaker of the two signals.
    """

    weights: tuple[tuple[str, float], ...] = (("bm25", 1.0), ("vector", 0.85))
    k: int = 60

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValidationError("rrf k must be at least 1", k=self.k)
        for name, weight in self.weights:
            if weight < 0:
                raise ValidationError("fusion weights must not be negative", retriever=name, weight=weight)

    def weight_for(self, retriever: str) -> float:
        for name, weight in self.weights:
            if name == retriever:
                return weight
        return 1.0


def reciprocal_rank_fusion(
    lists: tuple[RankedList, ...] | list[RankedList],
    *,
    weights: FusionWeights | None = None,
    k: int = 20,
) -> RankedList:
    """Fuse ranked lists by reciprocal rank.

    Complexity O(Σ|list|). The fused ``ScoredChunk`` keeps every contributing
    retriever's raw score in ``components``, so the API can show *why* a result
    surfaced — which retriever found it and where each ranked it.
    """
    if k < 0:
        raise ValidationError("k must not be negative", k=k)
    config = weights or FusionWeights()

    accumulated: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    components: dict[str, list[tuple[str, float]]] = {}
    sources: dict[str, list[str]] = {}

    for ranked in lists:
        weight = config.weight_for(ranked.retriever)
        for rank, item in enumerate(ranked.items, start=1):
            cid = item.chunk.id
            accumulated[cid] = accumulated.get(cid, 0.0) + weight / (config.k + rank)
            chunks[cid] = item.chunk
            components.setdefault(cid, []).extend(item.components or ((ranked.retriever, item.score),))
            components[cid].append((f"{ranked.retriever}_rank", float(rank)))
            sources.setdefault(cid, []).append(ranked.retriever)

    fused = [
        ScoredChunk(
            chunk=chunks[cid],
            score=score,
            source="+".join(sorted(set(sources[cid]))),
            components=(*components[cid], ("rrf", score)),
        )
        for cid, score in accumulated.items()
    ]
    return RankedList.of("rrf", fused).top(k)


def normalised_score_fusion(
    lists: tuple[RankedList, ...] | list[RankedList],
    *,
    weights: FusionWeights | None = None,
    k: int = 20,
) -> RankedList:
    """Min-max normalise each list to [0, 1], then take a weighted sum.

    Retains magnitude, which RRF discards, at the cost of being sensitive to
    outliers: one runaway BM25 score compresses every other document in that
    list toward zero. Offered as an alternative strategy, not the default.
    """
    config = weights or FusionWeights()
    accumulated: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    sources: dict[str, list[str]] = {}

    for ranked in lists:
        if not ranked.items:
            continue
        scores = [item.score for item in ranked.items]
        low, high = min(scores), max(scores)
        span = high - low
        weight = config.weight_for(ranked.retriever)
        for item in ranked.items:
            # A list where every score is identical carries no ordering
            # information; giving each member 1.0 says exactly that.
            normalised = 1.0 if span == 0 else (item.score - low) / span
            cid = item.chunk.id
            accumulated[cid] = accumulated.get(cid, 0.0) + weight * normalised
            chunks[cid] = item.chunk
            sources.setdefault(cid, []).append(ranked.retriever)

    fused = [
        ScoredChunk(
            chunk=chunks[cid],
            score=score,
            source="+".join(sorted(set(sources[cid]))),
            components=(("normalised", score),),
        )
        for cid, score in accumulated.items()
    ]
    return RankedList.of("normalised", fused).top(k)


@dataclass(frozen=True, slots=True)
class RerankWeights:
    """Named, inspectable feature weights.

    Every one of these is a hypothesis about what makes code evidence good, and
    every one can be argued with — which is the point. A learned cross-encoder
    would very likely score better and would be entirely opaque when it did not.
    """

    fusion: float = 1.0
    #: Fraction of query terms present verbatim in the chunk.
    term_overlap: float = 1.6
    #: The query names the chunk's enclosing symbol. Strongest single signal.
    symbol_match: float = 2.2
    #: Query terms appearing in the file path.
    path_match: float = 0.9
    #: The chunk looks like a complete construct rather than a fragment.
    structural: float = 0.5
    #: Documentation adjacent to code is unusually good evidence.
    has_docstring: float = 0.4
    #: Penalties. Test and generated code answer "how is this used" but rarely
    #: "how does this work", and vendored code is almost never the answer.
    test_penalty: float = -0.5
    generated_penalty: float = -1.2
    large_file_penalty: float = -0.3


_DOC_MARKERS = ('"""', "'''", "/**", "///", "//!", "#: ")


@dataclass(frozen=True, slots=True)
class Reranker:
    """Feature-based reranking of a fused candidate list."""

    weights: RerankWeights = RerankWeights()
    analyzer: Analyzer = DEFAULT_ANALYZER

    def rerank(self, query: str, candidates: RankedList, *, k: int = 10) -> RankedList:
        """Rescore and reorder. O(n · |query|) over the candidate set only.

        Reranking is applied to the fused top-N, never to the whole corpus —
        that is the entire reason a cheap first-stage retriever exists.
        """
        if k < 0:
            raise ValidationError("k must not be negative", k=k)
        if not candidates.items:
            return RankedList.of("rerank", ())

        query_terms = set(self.analyzer.analyze_query(query))
        raw_query = query.lower()
        # Normalise fusion scores within the candidate set so the fusion
        # feature is commensurate with the others regardless of which fusion
        # strategy produced them.
        top_fusion = max(item.score for item in candidates.items) or 1.0

        rescored: list[ScoredChunk] = []
        for item in candidates.items:
            features = self._features(item.chunk, query_terms, raw_query, item.score / top_fusion)
            score = sum(value * weight for value, weight in features)
            rescored.append(
                ScoredChunk(
                    chunk=item.chunk,
                    score=score,
                    source=item.source,
                    components=(*item.components, ("rerank", score)),
                )
            )
        return RankedList.of("rerank", rescored).top(k)

    def _features(
        self,
        chunk: Chunk,
        query_terms: set[str],
        raw_query: str,
        normalised_fusion: float,
    ) -> list[tuple[float, float]]:
        w = self.weights
        content_terms = set(self.analyzer.analyze(chunk.content))
        overlap = len(query_terms & content_terms) / len(query_terms) if query_terms else 0.0

        symbol_hit = 0.0
        if chunk.symbol:
            symbol_parts = set(self.analyzer.analyze(chunk.symbol))
            if chunk.symbol.lower() in raw_query:
                symbol_hit = 1.0
            elif symbol_parts and query_terms:
                symbol_hit = len(symbol_parts & query_terms) / len(symbol_parts)

        path_terms = set(self.analyzer.analyze(chunk.path))
        path_hit = len(path_terms & query_terms) / len(path_terms) if path_terms else 0.0

        # Diminishing returns on length: a 5-line chunk is probably a fragment,
        # a 40-line chunk is probably a whole function, and a 200-line chunk is
        # not more complete than the 40-line one.
        structural = min(1.0, math.log1p(chunk.span.length) / math.log(40.0))

        docstring = 1.0 if any(marker in chunk.content for marker in _DOC_MARKERS) else 0.0

        return [
            (normalised_fusion, w.fusion),
            (overlap, w.term_overlap),
            (symbol_hit, w.symbol_match),
            (path_hit, w.path_match),
            (structural, w.structural),
            (docstring, w.has_docstring),
            (1.0 if "test" in chunk.tags else 0.0, w.test_penalty),
            (1.0 if "generated" in chunk.tags else 0.0, w.generated_penalty),
            (1.0 if "large-file" in chunk.tags else 0.0, w.large_file_penalty),
        ]

    def explain(self, query: str, chunk: Chunk, fusion_score: float = 1.0) -> dict[str, float]:
        """Per-feature contributions for a single chunk."""
        names = (
            "fusion",
            "term_overlap",
            "symbol_match",
            "path_match",
            "structural",
            "has_docstring",
            "test_penalty",
            "generated_penalty",
            "large_file_penalty",
        )
        features = self._features(chunk, set(self.analyzer.analyze_query(query)), query.lower(), fusion_score)
        return {name: round(value * weight, 6) for name, (value, weight) in zip(names, features, strict=True)}


_WHITESPACE = re.compile(r"\s+")


def maximal_marginal_relevance(
    ranked: RankedList,
    *,
    k: int = 6,
    diversity: float = 0.35,
) -> RankedList:
    """Trade a little relevance for coverage.

    Without this, the top six results are frequently six overlapping windows of
    the same function — technically the best matches, and useless as context,
    because they answer one question six times instead of six questions once.

    Similarity between candidates is Jaccard over token sets: cheap, needs no
    embeddings at selection time, and is a good enough proxy for "these two
    chunks say the same thing". ``diversity`` is λ in the usual formulation;
    0 disables diversification entirely.
    """
    if not 0.0 <= diversity <= 1.0:
        raise ValidationError("diversity must lie in [0, 1]", diversity=diversity)
    if k <= 0 or not ranked.items:
        return RankedList.of(ranked.retriever, ())

    pool = list(ranked.items)
    tokens = {item.chunk.id: frozenset(_WHITESPACE.split(item.chunk.content.lower())) for item in pool}
    top = max(item.score for item in pool) or 1.0

    selected: list[ScoredChunk] = [pool.pop(0)]
    while pool and len(selected) < k:
        best_index, best_value = 0, -math.inf
        for index, candidate in enumerate(pool):
            redundancy = max(_jaccard(tokens[candidate.chunk.id], tokens[chosen.chunk.id]) for chosen in selected)
            value = (1.0 - diversity) * (candidate.score / top) - diversity * redundancy
            if value > best_value:
                best_index, best_value = index, value
        selected.append(pool.pop(best_index))

    # Preserve the MMR selection order; re-sorting by score here would undo the
    # diversification we just paid for.
    return RankedList(retriever=f"{ranked.retriever}+mmr", items=tuple(selected))


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0
