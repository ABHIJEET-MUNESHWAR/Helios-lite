"""BM25 Okapi over code chunks, implemented directly.

Why hand-rolled rather than a library: BM25 is forty lines of arithmetic, and
the interesting decisions are all in tokenisation and in what you do with the
scores afterwards — neither of which a library would make for us. Vendoring an
index implementation to avoid writing a summation would be a poor trade for a
system whose entire claim is that its retrieval is inspectable.

The scoring function is the standard one::

    score(q, d) = Σ_t idf(t) · f(t,d)·(k1+1) / (f(t,d) + k1·(1 - b + b·|d|/avgdl))

with the ``+0.5`` smoothed idf, floored at a small positive value. The floor
matters: unsmoothed idf goes *negative* for a term appearing in more than half
the corpus, which in a code repository is routine (``config``, ``error``,
``async``), and a negative contribution means matching a term makes a document
score worse. That is never what a user means.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .analyzer import DEFAULT_ANALYZER, Analyzer
from .documents import Chunk, RankedList, ScoredChunk
from .errors import IndexError_, ValidationError

__all__ = ["BM25Params", "BM25Index"]


@dataclass(frozen=True, slots=True)
class BM25Params:
    """Tuning constants.

    ``k1`` controls term-frequency saturation and ``b`` controls
    length normalisation. The defaults are the usual 1.2/0.75, except that
    ``b`` is lowered for code: chunk length in a repository correlates with
    *construct type* rather than with verbosity, so penalising long chunks as
    hard as you would penalise long prose systematically buries large,
    important functions.
    """

    k1: float = 1.2
    b: float = 0.62
    #: Lower bound on idf. See the module docstring for why this is not zero.
    min_idf: float = 0.01

    def __post_init__(self) -> None:
        if self.k1 < 0:
            raise ValidationError("k1 must not be negative", k1=self.k1)
        if not 0.0 <= self.b <= 1.0:
            raise ValidationError("b must lie in [0, 1]", b=self.b)


@dataclass(slots=True)
class BM25Index:
    """An inverted index with BM25 scoring.

    Mutable by design — indexing is a build phase — but queries never mutate,
    so a fully built index is safe to share across concurrent requests without
    a lock.
    """

    analyzer: Analyzer = DEFAULT_ANALYZER
    params: BM25Params = field(default_factory=BM25Params)

    _chunks: dict[str, Chunk] = field(default_factory=dict, init=False, repr=False)
    _postings: dict[str, dict[str, int]] = field(default_factory=lambda: defaultdict(dict), init=False, repr=False)
    _lengths: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _total_length: int = field(default=0, init=False, repr=False)

    # ---------------------------------------------------------------- build

    def add(self, chunk: Chunk) -> None:
        """Index one chunk. Re-adding the same id replaces it cleanly."""
        if chunk.id in self._chunks:
            self.remove(chunk.id)

        # Symbol and path are indexed alongside content. A user searching for
        # "chunking policy" should find `ChunkingPolicy` even when the phrase
        # never appears in a comment, and the path is often the single most
        # descriptive piece of text attached to a chunk.
        text = f"{chunk.path} {chunk.symbol or ''} {chunk.content}"
        terms = self.analyzer.analyze(text)
        if not terms:
            # Indexing a zero-term document would make it unreachable but still
            # drag the average length down and skew every other score.
            return

        counts = Counter(terms)
        self._chunks[chunk.id] = chunk
        self._lengths[chunk.id] = len(terms)
        self._total_length += len(terms)
        for term, frequency in counts.items():
            self._postings[term][chunk.id] = frequency

    def add_all(self, chunks: tuple[Chunk, ...] | list[Chunk]) -> None:
        for chunk in chunks:
            self.add(chunk)

    def remove(self, chunk_id: str) -> None:
        if chunk_id not in self._chunks:
            return
        self._total_length -= self._lengths.pop(chunk_id, 0)
        del self._chunks[chunk_id]
        empty = [
            term for term, posting in self._postings.items() if posting.pop(chunk_id, None) is not None and not posting
        ]
        # Drop emptied terms, or a long-lived index accumulates a vocabulary of
        # terms that match nothing and slow every query down.
        for term in empty:
            del self._postings[term]

    # ---------------------------------------------------------------- stats

    @property
    def size(self) -> int:
        return len(self._chunks)

    @property
    def vocabulary_size(self) -> int:
        return len(self._postings)

    @property
    def average_length(self) -> float:
        return self._total_length / len(self._chunks) if self._chunks else 0.0

    def document_frequency(self, term: str) -> int:
        return len(self._postings.get(term, ()))

    def idf(self, term: str) -> float:
        """Smoothed inverse document frequency, floored."""
        n = len(self._chunks)
        df = self.document_frequency(term)
        if n == 0:
            return 0.0
        value = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
        return max(value, self.params.min_idf)

    def get(self, chunk_id: str) -> Chunk | None:
        return self._chunks.get(chunk_id)

    def chunks(self) -> tuple[Chunk, ...]:
        return tuple(self._chunks.values())

    # ---------------------------------------------------------------- query

    def search(self, query: str, *, k: int = 20) -> RankedList:
        """Score the corpus against ``query`` and return the top ``k``.

        Complexity is O(Σ df(t)) over query terms — proportional to the number
        of documents actually containing a query term, not to the corpus. The
        idf floor means a very common term still contributes work; capping the
        posting list length would trade recall for latency and is not done
        here, where corpora are repository-sized.
        """
        if k < 0:
            raise ValidationError("k must not be negative", k=k)
        if not self._chunks:
            raise IndexError_("bm25 index is empty")

        terms = self.analyzer.analyze_query(query)
        if not terms:
            return RankedList.of("bm25", ())

        k1, b = self.params.k1, self.params.b
        avgdl = self.average_length or 1.0
        scores: dict[str, float] = defaultdict(float)

        # A repeated query term legitimately increases weight (a user typing
        # "cache cache invalidation" means it), so iterate the multiset.
        for term in terms:
            posting = self._postings.get(term)
            if not posting:
                continue
            idf = self.idf(term)
            for chunk_id, frequency in posting.items():
                length = self._lengths[chunk_id]
                denominator = frequency + k1 * (1.0 - b + b * length / avgdl)
                scores[chunk_id] += idf * frequency * (k1 + 1.0) / denominator

        items = [
            ScoredChunk(chunk=self._chunks[cid], score=score, source="bm25", components=(("bm25", score),))
            for cid, score in scores.items()
        ]
        return RankedList.of("bm25", items).top(k)

    def explain(self, query: str, chunk_id: str) -> dict[str, float]:
        """Per-term contribution for one chunk.

        Exposed over the API. "Why did this rank here?" is the first question
        anyone asks of a retrieval system, and a system that cannot answer it
        cannot be debugged or trusted.
        """
        if chunk_id not in self._chunks:
            raise IndexError_("unknown chunk", chunk_id=chunk_id)
        k1, b = self.params.k1, self.params.b
        avgdl = self.average_length or 1.0
        length = self._lengths[chunk_id]
        out: dict[str, float] = {}
        for term in self.analyzer.analyze_query(query):
            frequency = self._postings.get(term, {}).get(chunk_id, 0)
            if not frequency:
                continue
            denominator = frequency + k1 * (1.0 - b + b * length / avgdl)
            out[term] = out.get(term, 0.0) + self.idf(term) * frequency * (k1 + 1.0) / denominator
        return out
