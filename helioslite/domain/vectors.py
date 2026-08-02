"""Semantic retrieval: embeddings and a flat cosine index.

The embedder here is a deterministic hashing encoder, not a neural model. That
is a deliberate choice with a clear boundary: :class:`Embedder` is a protocol,
and :class:`HashingEmbedder` is the default implementation that ships. Wiring in
``sentence-transformers`` means providing another implementation and changing
one line in the container — no call site moves.

Shipping the hashing encoder as the default buys three things that matter more
than raw quality for this system: tests that run in milliseconds with no model
download, byte-identical results on every machine so the evaluation harness
measures *code* changes rather than model nondeterminism, and no 400 MB
dependency in the container image. Its accuracy ceiling is real and is stated
plainly in EVALUATION.md.

The index is exact (flat) rather than approximate. At repository scale — tens
of thousands of chunks — a vectorised NumPy dot product over the whole matrix
takes single-digit milliseconds, and an HNSW graph would add a recall
approximation, a build step and a large amount of code to save time that is not
on the critical path. The trade would reverse above roughly a million chunks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol, Sequence, runtime_checkable

import numpy as np

from .analyzer import DEFAULT_ANALYZER, Analyzer
from .documents import Chunk, RankedList, ScoredChunk
from .errors import IndexError_, ValidationError

__all__ = ["Embedder", "HashingEmbedder", "VectorIndex", "cosine"]


@runtime_checkable
class Embedder(Protocol):
    """Anything that turns text into a fixed-width unit vector."""

    @property
    def dimensions(self) -> int: ...

    def embed(self, text: str) -> np.ndarray: ...

    def embed_many(self, texts: Sequence[str]) -> np.ndarray: ...


@dataclass(frozen=True, slots=True)
class HashingEmbedder:
    """Deterministic feature hashing with sub-word and bigram features.

    Three feature families are hashed into the same space:

    * unigram terms from the code analyzer, weighted by ``log(1 + tf)`` so that
      a term repeated forty times does not dominate the vector;
    * adjacent term bigrams, which recover a little of the word-order signal a
      bag of words throws away (``read_file`` vs ``file_read``);
    * character 4-grams of the raw text, which give partial credit for
      misspellings and for identifiers the splitter did not split.

    The signed-hash trick (a second hash decides the sign) keeps collisions
    unbiased: colliding features cancel in expectation rather than accumulating.
    """

    dimensions_: int = 384
    analyzer: Analyzer = DEFAULT_ANALYZER
    use_bigrams: bool = True
    use_char_ngrams: bool = True
    char_ngram_size: int = 4
    seed: int = 0x48454C49  # "HELI"

    def __post_init__(self) -> None:
        if self.dimensions_ < 8:
            raise ValidationError("embedding dimensions must be at least 8", dimensions=self.dimensions_)
        if self.char_ngram_size < 2:
            raise ValidationError("char ngram size must be at least 2", size=self.char_ngram_size)

    @property
    def dimensions(self) -> int:
        return self.dimensions_

    def _bucket(self, feature: str) -> tuple[int, float]:
        # Python's `hash` is salted per process, which would make embeddings
        # non-reproducible across restarts and quietly invalidate a persisted
        # index. A stable hash is mandatory here, not a nicety.
        h = _fnv1a(feature, self.seed)
        index = h % self.dimensions_
        sign = 1.0 if (h >> 32) & 1 else -1.0
        return index, sign

    def embed(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dimensions_, dtype=np.float32)
        terms = self.analyzer.analyze(text)

        counts: dict[str, int] = {}
        for term in terms:
            counts[term] = counts.get(term, 0) + 1
        for term, count in counts.items():
            index, sign = self._bucket(term)
            vector[index] += sign * math.log1p(count)

        if self.use_bigrams:
            for left, right in zip(terms, terms[1:], strict=False):
                index, sign = self._bucket(f"{left}\x1f{right}")
                vector[index] += sign * 0.5

        if self.use_char_ngrams:
            lowered = text.lower()
            n = self.char_ngram_size
            # Cap the scan: a 10 000-line chunk would otherwise contribute
            # hundreds of thousands of near-duplicate character features and
            # drown the term signal.
            for i in range(0, min(len(lowered), 4096) - n + 1):
                index, sign = self._bucket(f"#{lowered[i : i + n]}")
                vector[index] += sign * 0.25

        return _normalise(vector)

    def embed_many(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimensions_), dtype=np.float32)
        return np.vstack([self.embed(text) for text in texts])


def _fnv1a(text: str, seed: int) -> int:
    """FNV-1a, 64-bit. Stable across processes, machines and Python versions."""
    h = 0xCBF29CE484222325 ^ seed
    for byte in text.encode("utf-8"):
        h ^= byte
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def _normalise(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        # An all-zero vector has no direction; cosine against it is undefined.
        # Returning it as-is keeps the caller's shape contract, and the index
        # scores it as 0 similarity against everything, which is correct.
        return vector
    return (vector / norm).astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity, safe for zero vectors."""
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(a, b) / denominator)


@dataclass(slots=True)
class VectorIndex:
    """Exact nearest-neighbour search over unit vectors.

    Vectors are stored pre-normalised, so cosine similarity reduces to a single
    matrix-vector product. The matrix is rebuilt lazily and cached; adding a
    chunk invalidates it. Rebuilding on every add would make bulk indexing
    quadratic, and rebuilding on every *query* would make queries slow — the
    dirty flag is what keeps both cheap.
    """

    embedder: Embedder = field(default_factory=HashingEmbedder)

    _ids: list[str] = field(default_factory=list, init=False, repr=False)
    _chunks: dict[str, Chunk] = field(default_factory=dict, init=False, repr=False)
    _vectors: dict[str, np.ndarray] = field(default_factory=dict, init=False, repr=False)
    _matrix: np.ndarray | None = field(default=None, init=False, repr=False)

    def add(self, chunk: Chunk, vector: np.ndarray | None = None) -> None:
        if chunk.id in self._chunks:
            self.remove(chunk.id)
        text = f"{chunk.path} {chunk.symbol or ''}\n{chunk.content}"
        embedding = _normalise(vector if vector is not None else self.embedder.embed(text))
        if embedding.shape != (self.embedder.dimensions,):
            raise ValidationError(
                "embedding dimensionality mismatch",
                expected=self.embedder.dimensions,
                got=int(embedding.shape[0]) if embedding.ndim else 0,
            )
        self._ids.append(chunk.id)
        self._chunks[chunk.id] = chunk
        self._vectors[chunk.id] = embedding
        self._matrix = None

    def add_all(self, chunks: tuple[Chunk, ...] | list[Chunk]) -> None:
        """Bulk insert, embedding in one batch.

        A batched embedder (a real model on a GPU) is dramatically faster per
        item than a loop of single calls, and this is the method that gives it
        the chance.
        """
        fresh = [c for c in chunks if c.id not in self._chunks]
        if not fresh:
            return
        texts = [f"{c.path} {c.symbol or ''}\n{c.content}" for c in fresh]
        matrix = self.embedder.embed_many(texts)
        for chunk, vector in zip(fresh, matrix, strict=True):
            self.add(chunk, vector)

    def remove(self, chunk_id: str) -> None:
        if chunk_id not in self._chunks:
            return
        self._ids.remove(chunk_id)
        del self._chunks[chunk_id]
        del self._vectors[chunk_id]
        self._matrix = None

    @property
    def size(self) -> int:
        return len(self._ids)

    def get(self, chunk_id: str) -> Chunk | None:
        return self._chunks.get(chunk_id)

    def vector_of(self, chunk_id: str) -> np.ndarray | None:
        return self._vectors.get(chunk_id)

    def _materialise(self) -> np.ndarray:
        if self._matrix is None:
            if not self._ids:
                self._matrix = np.zeros((0, self.embedder.dimensions), dtype=np.float32)
            else:
                self._matrix = np.vstack([self._vectors[cid] for cid in self._ids])
        return self._matrix

    def search(self, query: str, *, k: int = 20, min_score: float = 0.0) -> RankedList:
        """Top-``k`` by cosine similarity.

        O(n·d) with a small constant — one BLAS call. ``argpartition`` selects
        the top k in O(n) rather than sorting all n, which matters once n is
        large and k is 20.
        """
        if k < 0:
            raise ValidationError("k must not be negative", k=k)
        if not self._ids:
            raise IndexError_("vector index is empty")
        if k == 0:
            return RankedList.of("vector", ())

        query_vector = _normalise(self.embedder.embed(query))
        matrix = self._materialise()
        similarities = matrix @ query_vector

        take = min(k, len(self._ids))
        top = np.argpartition(-similarities, take - 1)[:take]

        items = []
        for position in top:
            score = float(similarities[position])
            if score < min_score:
                continue
            chunk = self._chunks[self._ids[int(position)]]
            items.append(ScoredChunk(chunk=chunk, score=score, source="vector", components=(("vector", score),)))
        return RankedList.of("vector", items)
