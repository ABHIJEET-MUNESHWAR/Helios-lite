"""BM25 lexical retrieval and the hashing vector index."""

from __future__ import annotations

import math

import pytest

from helioslite.domain.documents import Chunk, Language, Span
from helioslite.domain.errors import IndexError_
from helioslite.domain.lexical import BM25Index, BM25Params
from helioslite.domain.vectors import HashingEmbedder, VectorIndex, cosine


def _chunk(cid: str, content: str, path: str = "src/a.py", symbol: str | None = None) -> Chunk:
    return Chunk(
        id=cid,
        repository="r",
        revision="HEAD",
        path=path,
        span=Span(1, 10),
        content=content,
        language=Language.PYTHON,
        symbol=symbol,
    )


class TestBM25Index:
    def test_empty_index_refuses_to_search(self) -> None:
        # Returning an empty list would be indistinguishable from "nothing
        # matched", hiding a service that was never indexed.
        with pytest.raises(IndexError_):
            BM25Index().search("anything")

    def test_finds_an_exact_term(self, lexical: BM25Index) -> None:
        results = lexical.search("TokenBucket", k=5)
        assert any("rate_limit" in item.chunk.path for item in results.items)

    def test_size_and_vocabulary(self, lexical: BM25Index) -> None:
        assert lexical.size > 0
        assert lexical.vocabulary_size > 0

    def test_add_is_idempotent_by_id(self) -> None:
        index = BM25Index()
        chunk = _chunk("a", "token bucket")
        index.add(chunk)
        index.add(chunk)
        assert index.size == 1

    def test_remove_updates_statistics(self) -> None:
        index = BM25Index()
        index.add(_chunk("a", "alpha beta"))
        index.add(_chunk("b", "beta gamma"))
        before = index.document_frequency("beta")
        index.remove("a")
        assert index.size == 1
        assert index.document_frequency("beta") == before - 1

    def test_remove_unknown_is_a_no_op(self) -> None:
        index = BM25Index()
        index.add(_chunk("a", "x"))
        index.remove("missing")
        assert index.size == 1

    def test_average_length_tracks_documents(self) -> None:
        index = BM25Index()
        index.add(_chunk("a", "one two three four"))
        first = index.average_length
        index.add(_chunk("b", "one"))
        assert index.average_length < first

    def test_idf_falls_as_a_term_becomes_common(self) -> None:
        index = BM25Index()
        for i in range(10):
            index.add(_chunk(f"c{i}", "common term"))
        common = index.idf("common")
        index.add(_chunk("rare", "unicorn"))
        assert index.idf("unicorn") > common

    def test_idf_is_floored(self) -> None:
        # A term in every document has an IDF that goes negative under the
        # classic formula, which would let a stopword *reduce* a document's
        # score below one that lacks it entirely.
        index = BM25Index(params=BM25Params(min_idf=0.01))
        for i in range(5):
            index.add(_chunk(f"c{i}", "ubiquitous"))
        assert index.idf("ubiquitous") >= 0.01

    def test_scores_are_positive_and_descending(self, lexical: BM25Index) -> None:
        results = lexical.search("token rate limit", k=5)
        scores = [item.score for item in results.items]
        assert scores == sorted(scores, reverse=True)
        assert all(score > 0 for score in scores)

    def test_k_bounds_the_result_size(self, lexical: BM25Index) -> None:
        assert len(lexical.search("token", k=2)) <= 2

    def test_unmatched_query_returns_nothing(self, lexical: BM25Index) -> None:
        assert len(lexical.search("zzzzqqqqxxxx", k=5)) == 0

    def test_path_is_searchable(self, lexical: BM25Index) -> None:
        # Indexing the path lets "where is rate_limit.py" work without any
        # special-case filename handling.
        results = lexical.search("rate_limit", k=5)
        assert any("rate_limit" in item.chunk.path for item in results.items)

    def test_explain_returns_per_term_contributions(self, lexical: BM25Index) -> None:
        results = lexical.search("token", k=1)
        chunk_id = results.items[0].chunk.id
        detail = lexical.explain("token", chunk_id)
        assert detail
        assert all(isinstance(value, float) for value in detail.values())

    def test_explain_of_unknown_chunk_raises(self, lexical: BM25Index) -> None:
        # Returning `{}` would be indistinguishable from "this chunk matched no
        # query terms", which is a legitimate and very different answer.
        with pytest.raises(IndexError_):
            lexical.explain("token", "not-a-chunk")

    def test_get_returns_the_chunk(self, lexical: BM25Index) -> None:
        first = next(iter(lexical.chunks()))
        assert lexical.get(first.id) is first

    def test_longer_documents_are_penalised(self) -> None:
        # Length normalisation is why a 500-line file that mentions a term once
        # does not outrank the 5-line function that is about it.
        index = BM25Index()
        index.add(_chunk("short", "token"))
        index.add(_chunk("long", "token " + " ".join(f"filler{i}" for i in range(200))))
        results = index.search("token", k=2)
        assert results.ids()[0] == "short"


class TestHashingEmbedder:
    def test_dimensions_are_respected(self) -> None:
        assert len(HashingEmbedder(dimensions_=64).embed("hello world")) == 64

    def test_is_deterministic(self) -> None:
        embedder = HashingEmbedder(dimensions_=64)
        assert list(embedder.embed("stable")) == list(embedder.embed("stable"))

    def test_vectors_are_unit_length(self) -> None:
        vector = HashingEmbedder(dimensions_=64).embed("some content here")
        assert math.isclose(float((vector**2).sum()) ** 0.5, 1.0, rel_tol=1e-6)

    def test_similar_text_is_closer_than_dissimilar(self) -> None:
        embedder = HashingEmbedder(dimensions_=256)
        base = embedder.embed("rate limiting token bucket burst")
        similar = embedder.embed("token bucket rate limit burst size")
        different = embedder.embed("sql migration partition shard postgres")
        assert cosine(base, similar) > cosine(base, different)

    def test_empty_text_does_not_divide_by_zero(self) -> None:
        vector = HashingEmbedder(dimensions_=32).embed("")
        assert len(vector) == 32

    def test_embed_many_matches_embed(self) -> None:
        embedder = HashingEmbedder(dimensions_=32)
        matrix = embedder.embed_many(["alpha", "beta"])
        assert matrix.shape == (2, 32)
        assert list(matrix[0]) == list(embedder.embed("alpha"))

    def test_char_ngrams_survive_typos(self) -> None:
        # Character n-grams are what make `TokenBucket` and `TokenBuckets`
        # near-neighbours despite sharing no whole token.
        embedder = HashingEmbedder(dimensions_=256)
        assert cosine(embedder.embed("TokenBucket"), embedder.embed("TokenBuckets")) > 0.3


class TestVectorIndex:
    def test_empty_index_refuses_to_search(self) -> None:
        with pytest.raises(IndexError_):
            VectorIndex().search("anything")

    def test_finds_semantically_related_code(self, semantic: VectorIndex) -> None:
        results = semantic.search("throttling requests per second", k=5)
        assert len(results) > 0

    def test_scores_are_bounded_by_one(self, semantic: VectorIndex) -> None:
        for item in semantic.search("token", k=5).items:
            assert -1.0001 <= item.score <= 1.0001

    def test_min_score_filters(self, semantic: VectorIndex) -> None:
        assert len(semantic.search("token", k=10, min_score=0.99)) <= len(semantic.search("token", k=10, min_score=0.0))

    def test_remove_invalidates_the_matrix_cache(self) -> None:
        # A stale cached matrix would keep returning a removed chunk — the
        # classic "deleted document still appears in search" bug.
        index = VectorIndex(embedder=HashingEmbedder(dimensions_=64))
        index.add(_chunk("a", "alpha content"))
        index.add(_chunk("b", "beta content"))
        index.search("alpha", k=2)
        index.remove("a")
        assert "a" not in index.search("alpha", k=2).ids()
        assert index.size == 1

    def test_add_all_then_size(self) -> None:
        index = VectorIndex(embedder=HashingEmbedder(dimensions_=64))
        index.add_all([_chunk("a", "x"), _chunk("b", "y")])
        assert index.size == 2

    def test_vector_of_returns_the_stored_embedding(self) -> None:
        index = VectorIndex(embedder=HashingEmbedder(dimensions_=64))
        index.add(_chunk("a", "content"))
        assert index.vector_of("a") is not None
        assert index.vector_of("missing") is None

    def test_precomputed_vector_is_used(self) -> None:
        # Batch indexing embeds once and passes the vector in; if `add` re-embedded
        # the content it would silently double the cost of every index build.
        embedder = HashingEmbedder(dimensions_=64)
        index = VectorIndex(embedder=embedder)
        vector = embedder.embed("precomputed")
        index.add(_chunk("a", "ignored content"), vector=vector)
        stored = index.vector_of("a")
        assert cosine(stored, vector) > 0.999
        assert cosine(stored, embedder.embed("ignored content")) < 0.9

    def test_k_larger_than_the_index(self, semantic: VectorIndex) -> None:
        assert len(semantic.search("token", k=10_000)) <= semantic.size


class TestCosine:
    def test_identical_vectors(self) -> None:
        vector = HashingEmbedder(dimensions_=32).embed("same")
        assert math.isclose(cosine(vector, vector), 1.0, rel_tol=1e-6)

    def test_zero_vector_does_not_raise(self) -> None:
        import numpy as np

        zero = np.zeros(8, dtype=np.float32)
        assert cosine(zero, zero) == 0.0
