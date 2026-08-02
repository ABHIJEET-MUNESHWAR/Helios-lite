"""The retrieval pipeline: the composition of everything in this package.

    query ─┬─ BM25 ────────┐
           │               ├─ RRF ─ rerank ─ MMR ─ evidence
           └─ vector ──────┘

Each stage narrows: retrieve widely and cheaply, fuse, then spend the expensive
scoring only on the survivors. Retrieving 200 candidates and reranking 20 costs
a fraction of reranking 200 and loses almost nothing, because a document the
first stage did not rank in its top 200 was never going to be the answer.

The pipeline is a Strategy composition rather than a hard-coded sequence: the
fusion function and the reranker are injected, so an A/B between RRF and
normalised-score fusion is a constructor argument and an evaluation run, not a
code change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

from .documents import Chunk, RankedList
from .errors import IndexError_, RetrievalError, ValidationError
from .fusion import FusionWeights, Reranker, maximal_marginal_relevance, reciprocal_rank_fusion
from .lexical import BM25Index
from .vectors import VectorIndex

__all__ = ["RetrievalConfig", "RetrievalOutcome", "Retriever", "HybridRetriever"]

FusionFn = Callable[..., RankedList]


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    """Stage widths and switches.

    The defaults implement the funnel described above: 60 candidates per
    retriever, fused to 40, reranked to 12, diversified to 8. Eight chunks of
    60 lines is roughly 6 000 tokens of evidence — enough to answer a real
    question, small enough to leave room for the model to reason.
    """

    candidates_per_retriever: int = 60
    fusion_top_k: int = 40
    rerank_top_k: int = 12
    final_k: int = 8
    use_lexical: bool = True
    use_semantic: bool = True
    use_rerank: bool = True
    use_diversity: bool = True
    diversity: float = 0.3
    min_semantic_score: float = 0.05
    weights: FusionWeights = field(default_factory=FusionWeights)

    def __post_init__(self) -> None:
        if not (self.use_lexical or self.use_semantic):
            raise ValidationError("at least one retriever must be enabled")
        for name, value in (
            ("candidates_per_retriever", self.candidates_per_retriever),
            ("fusion_top_k", self.fusion_top_k),
            ("rerank_top_k", self.rerank_top_k),
            ("final_k", self.final_k),
        ):
            if value < 1:
                raise ValidationError(f"{name} must be at least 1", value=value)
        if self.final_k > self.rerank_top_k:
            # A final width wider than the rerank width would silently return
            # unreranked results padded onto reranked ones — the kind of bug
            # that shows up as "quality got worse when we asked for more".
            raise ValidationError(
                "final_k must not exceed rerank_top_k",
                final_k=self.final_k,
                rerank_top_k=self.rerank_top_k,
            )


@dataclass(frozen=True, slots=True)
class RetrievalOutcome:
    """Results plus the intermediate lists that produced them.

    The stage-by-stage lists are returned, not just logged, because "the answer
    was wrong" is almost always answered by "which stage dropped the right
    chunk?" — and that question is unanswerable after the fact if only the
    final list survives.
    """

    query: str
    results: RankedList
    lexical: RankedList | None = None
    semantic: RankedList | None = None
    fused: RankedList | None = None
    reranked: RankedList | None = None

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        return tuple(item.chunk for item in self.results.items)

    def stage_sizes(self) -> dict[str, int]:
        return {
            "lexical": len(self.lexical) if self.lexical else 0,
            "semantic": len(self.semantic) if self.semantic else 0,
            "fused": len(self.fused) if self.fused else 0,
            "reranked": len(self.reranked) if self.reranked else 0,
            "final": len(self.results),
        }


class Retriever(Protocol):
    """The seam the application layer depends on."""

    def retrieve(self, query: str, *, k: int | None = None) -> RetrievalOutcome: ...


@dataclass(slots=True)
class HybridRetriever:
    """Lexical + semantic retrieval with fusion, reranking and diversification."""

    lexical: BM25Index
    semantic: VectorIndex
    config: RetrievalConfig = field(default_factory=RetrievalConfig)
    reranker: Reranker = field(default_factory=Reranker)
    fuse: FusionFn = reciprocal_rank_fusion

    def retrieve(self, query: str, *, k: int | None = None) -> RetrievalOutcome:
        if not query.strip():
            raise ValidationError("query must not be empty")

        config = self.config
        final_k = k if k is not None else config.final_k
        if final_k < 1:
            raise ValidationError("k must be at least 1", k=final_k)

        lexical_results: RankedList | None = None
        semantic_results: RankedList | None = None

        # An empty index raises IndexError_ from the index itself. Here that is
        # tolerated per-retriever: a semantic index that has not finished
        # building must not take down lexical search that has.
        if config.use_lexical:
            try:
                lexical_results = self.lexical.search(query, k=config.candidates_per_retriever)
            except IndexError_:
                lexical_results = None

        if config.use_semantic:
            try:
                semantic_results = self.semantic.search(
                    query,
                    k=config.candidates_per_retriever,
                    min_score=config.min_semantic_score,
                )
            except IndexError_:
                semantic_results = None

        available = [r for r in (lexical_results, semantic_results) if r is not None]
        if not available:
            raise RetrievalError("no retriever produced candidates; is the index built?", query=query)

        fused = (
            self.fuse(available, weights=config.weights, k=config.fusion_top_k)
            if len(available) > 1
            else available[0].top(config.fusion_top_k)
        )

        reranked = (
            self.reranker.rerank(query, fused, k=config.rerank_top_k)
            if config.use_rerank
            else fused.top(config.rerank_top_k)
        )

        results = (
            maximal_marginal_relevance(reranked, k=final_k, diversity=config.diversity)
            if config.use_diversity
            else reranked.top(final_k)
        )

        return RetrievalOutcome(
            query=query,
            results=results,
            lexical=lexical_results,
            semantic=semantic_results,
            fused=fused,
            reranked=reranked,
        )

    def explain(self, query: str, chunk_id: str) -> dict[str, object]:
        """Why did this chunk score as it did, stage by stage."""
        chunk = self.lexical.get(chunk_id) or self.semantic.get(chunk_id)
        if chunk is None:
            raise IndexError_("unknown chunk", chunk_id=chunk_id)
        return {
            "chunk": chunk.label,
            "bm25_terms": self.lexical.explain(query, chunk_id) if self.lexical.get(chunk_id) else {},
            "rerank_features": self.reranker.explain(query, chunk),
        }
