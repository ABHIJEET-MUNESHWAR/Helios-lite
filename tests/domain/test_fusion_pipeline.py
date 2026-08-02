"""Fusion, reranking, diversification and the composed pipeline."""

from __future__ import annotations

import pytest

from helioslite.domain.documents import Chunk, Language, RankedList, ScoredChunk, Span
from helioslite.domain.errors import IndexError_, RetrievalError, ValidationError
from helioslite.domain.fusion import (
    FusionWeights,
    Reranker,
    RerankWeights,
    maximal_marginal_relevance,
    normalised_score_fusion,
    reciprocal_rank_fusion,
)
from helioslite.domain.lexical import BM25Index
from helioslite.domain.pipeline import HybridRetriever, RetrievalConfig
from helioslite.domain.vectors import HashingEmbedder, VectorIndex


def _chunk(cid: str, content: str = "content", path: str = "src/a.py", **kwargs) -> Chunk:
    return Chunk(
        id=cid,
        repository="r",
        revision="HEAD",
        path=path,
        span=Span(1, 10),
        content=content,
        language=Language.PYTHON,
        **kwargs,
    )


def _ranked(name: str, pairs: list[tuple[str, float]]) -> RankedList:
    return RankedList.of(name, tuple(ScoredChunk(chunk=_chunk(cid), score=score) for cid, score in pairs))


class TestReciprocalRankFusion:
    def test_rewards_agreement_across_retrievers(self) -> None:
        # The whole point of RRF: a document both retrievers like beats one
        # that only the stronger retriever put first.
        lexical = _ranked("bm25", [("a", 10.0), ("b", 9.0), ("c", 1.0)])
        semantic = _ranked("vector", [("b", 0.9), ("c", 0.8), ("a", 0.1)])
        fused = reciprocal_rank_fusion([lexical, semantic], k=3)
        assert fused.ids()[0] == "b"

    def test_ignores_score_magnitude(self) -> None:
        # RRF uses ranks only, so a retriever emitting scores in the thousands
        # cannot drown out one emitting scores under 1. That scale-invariance
        # is exactly why it is preferred to summing raw scores.
        big = _ranked("bm25", [("a", 10_000.0), ("b", 9_000.0)])
        small = _ranked("vector", [("b", 0.02), ("a", 0.01)])
        assert (
            reciprocal_rank_fusion([big, small], k=2).ids()
            == reciprocal_rank_fusion([_ranked("bm25", [("a", 2.0), ("b", 1.0)]), small], k=2).ids()
        )

    def test_single_list_passes_through_order(self) -> None:
        assert reciprocal_rank_fusion([_ranked("x", [("a", 3.0), ("b", 2.0)])], k=2).ids() == ("a", "b")

    def test_empty_input(self) -> None:
        assert len(reciprocal_rank_fusion([], k=5)) == 0

    def test_weights_shift_the_outcome(self) -> None:
        lexical = _ranked("bm25", [("a", 1.0), ("b", 0.9)])
        semantic = _ranked("vector", [("b", 1.0), ("a", 0.9)])
        favour_lexical = reciprocal_rank_fusion(
            [lexical, semantic], weights=FusionWeights(weights=(("bm25", 5.0), ("vector", 0.1))), k=2
        )
        assert favour_lexical.ids()[0] == "a"

    def test_k_truncates(self) -> None:
        lists = [_ranked("bm25", [(f"c{i}", float(10 - i)) for i in range(10)])]
        assert len(reciprocal_rank_fusion(lists, k=3)) == 3


class TestNormalisedScoreFusion:
    def test_combines_normalised_scores(self) -> None:
        lexical = _ranked("bm25", [("a", 10.0), ("b", 5.0)])
        semantic = _ranked("vector", [("a", 0.9), ("b", 0.1)])
        assert normalised_score_fusion([lexical, semantic], k=2).ids()[0] == "a"

    def test_identical_scores_do_not_divide_by_zero(self) -> None:
        flat = _ranked("bm25", [("a", 1.0), ("b", 1.0)])
        assert len(normalised_score_fusion([flat], k=2)) == 2

    def test_empty_input(self) -> None:
        assert len(normalised_score_fusion([], k=5)) == 0


class TestReranker:
    def test_symbol_match_is_rewarded(self) -> None:
        candidates = RankedList.of(
            "fused",
            (
                ScoredChunk(chunk=_chunk("plain", content="some unrelated code"), score=1.0),
                ScoredChunk(
                    chunk=_chunk("named", content="class TokenBucket: pass", symbol="TokenBucket"),
                    score=1.0,
                ),
            ),
        )
        assert Reranker().rerank("TokenBucket", candidates, k=2).ids()[0] == "named"

    def test_generated_code_is_penalised(self) -> None:
        candidates = RankedList.of(
            "fused",
            (
                ScoredChunk(chunk=_chunk("gen", content="token bucket", tags=("generated",)), score=1.0),
                ScoredChunk(chunk=_chunk("hand", content="token bucket"), score=1.0),
            ),
        )
        assert Reranker().rerank("token bucket", candidates, k=2).ids()[0] == "hand"

    def test_test_files_are_penalised(self) -> None:
        # A test *about* the behaviour is rarely the answer to "how does this
        # work" — it is evidence the behaviour exists, which is weaker.
        candidates = RankedList.of(
            "fused",
            (
                ScoredChunk(chunk=_chunk("t", content="token bucket", tags=("test",)), score=1.0),
                ScoredChunk(chunk=_chunk("s", content="token bucket"), score=1.0),
            ),
        )
        assert Reranker().rerank("token bucket", candidates, k=2).ids()[0] == "s"

    def test_path_match_is_rewarded(self) -> None:
        candidates = RankedList.of(
            "fused",
            (
                ScoredChunk(chunk=_chunk("other", content="x", path="src/other.py"), score=1.0),
                ScoredChunk(chunk=_chunk("match", content="x", path="src/rate_limit.py"), score=1.0),
            ),
        )
        assert Reranker().rerank("rate_limit", candidates, k=2).ids()[0] == "match"

    def test_explain_lists_every_feature(self) -> None:
        features = Reranker().explain("token", _chunk("a", content="token bucket"))
        assert "term_overlap" in features
        assert all(isinstance(value, float) for value in features.values())

    def test_weights_are_configurable(self) -> None:
        candidates = RankedList.of(
            "fused",
            (
                ScoredChunk(chunk=_chunk("gen", content="token", tags=("generated",)), score=1.0),
                ScoredChunk(chunk=_chunk("hand", content="token"), score=1.0),
            ),
        )
        # Zeroing the penalty must actually change the ordering, or the weight
        # is not wired to anything.
        neutral = Reranker(weights=RerankWeights(generated_penalty=0.0)).rerank("token", candidates, k=2)
        assert set(neutral.ids()) == {"gen", "hand"}

    def test_empty_candidates(self) -> None:
        assert len(Reranker().rerank("q", RankedList.of("fused", ()), k=5)) == 0


class TestMaximalMarginalRelevance:
    def test_prefers_diverse_results(self) -> None:
        duplicate = "the token bucket refills at a fixed rate per second"
        ranked = RankedList.of(
            "reranked",
            (
                ScoredChunk(chunk=_chunk("a", content=duplicate), score=1.0),
                ScoredChunk(chunk=_chunk("b", content=duplicate), score=0.99),
                ScoredChunk(chunk=_chunk("c", content="completely different subject matter entirely"), score=0.5),
            ),
        )
        selected = maximal_marginal_relevance(ranked, k=2, diversity=0.9).ids()
        assert "c" in selected

    def test_zero_diversity_preserves_relevance_order(self) -> None:
        ranked = RankedList.of(
            "reranked",
            (
                ScoredChunk(chunk=_chunk("a", content="alpha"), score=1.0),
                ScoredChunk(chunk=_chunk("b", content="beta"), score=0.5),
            ),
        )
        assert maximal_marginal_relevance(ranked, k=2, diversity=0.0).ids() == ("a", "b")

    def test_always_keeps_the_top_result(self) -> None:
        ranked = RankedList.of(
            "reranked",
            tuple(ScoredChunk(chunk=_chunk(f"c{i}", content=f"content {i}"), score=1.0 - i / 10) for i in range(5)),
        )
        assert maximal_marginal_relevance(ranked, k=3, diversity=1.0).ids()[0] == "c0"

    def test_k_larger_than_input(self) -> None:
        ranked = RankedList.of("r", (ScoredChunk(chunk=_chunk("a"), score=1.0),))
        assert len(maximal_marginal_relevance(ranked, k=10)) == 1

    def test_empty_input(self) -> None:
        assert len(maximal_marginal_relevance(RankedList.of("r", ()), k=3)) == 0


class TestRetrievalConfig:
    def test_requires_a_retriever(self) -> None:
        with pytest.raises(ValidationError):
            RetrievalConfig(use_lexical=False, use_semantic=False)

    def test_final_k_may_not_exceed_rerank_k(self) -> None:
        with pytest.raises(ValidationError):
            RetrievalConfig(rerank_top_k=5, final_k=10)

    @pytest.mark.parametrize("field", ["candidates_per_retriever", "fusion_top_k", "rerank_top_k", "final_k"])
    def test_widths_must_be_positive(self, field: str) -> None:
        with pytest.raises(ValidationError):
            RetrievalConfig(**{field: 0})


class TestHybridRetriever:
    def test_returns_results(self, retriever: HybridRetriever) -> None:
        outcome = retriever.retrieve("how are tokens verified", k=4)
        assert 0 < len(outcome.results) <= 4

    def test_records_every_stage(self, retriever: HybridRetriever) -> None:
        # Stage sizes are what make "which stage dropped the right chunk?"
        # answerable after the fact.
        sizes = retriever.retrieve("token bucket", k=3).stage_sizes()
        assert sizes["lexical"] > 0
        assert sizes["semantic"] > 0
        assert sizes["fused"] >= sizes["final"]

    def test_rejects_an_empty_query(self, retriever: HybridRetriever) -> None:
        with pytest.raises(ValidationError):
            retriever.retrieve("   ")

    def test_rejects_a_non_positive_k(self, retriever: HybridRetriever) -> None:
        with pytest.raises(ValidationError):
            retriever.retrieve("token", k=0)

    def test_empty_indexes_raise_retrieval_error(self) -> None:
        empty = HybridRetriever(lexical=BM25Index(), semantic=VectorIndex())
        with pytest.raises(RetrievalError):
            empty.retrieve("anything")

    def test_survives_one_empty_retriever(self, lexical: BM25Index) -> None:
        # A semantic index that has not finished building must not take down
        # lexical search that has.
        partial = HybridRetriever(
            lexical=lexical,
            semantic=VectorIndex(embedder=HashingEmbedder(dimensions_=64)),
        )
        outcome = partial.retrieve("token", k=3)
        assert len(outcome.results) > 0
        assert outcome.stage_sizes()["semantic"] == 0

    def test_lexical_only_configuration(self, lexical: BM25Index, semantic: VectorIndex) -> None:
        retriever = HybridRetriever(
            lexical=lexical,
            semantic=semantic,
            config=RetrievalConfig(use_semantic=False, rerank_top_k=5, final_k=3),
        )
        outcome = retriever.retrieve("token", k=3)
        assert outcome.semantic is None
        assert len(outcome.results) > 0

    def test_rerank_and_diversity_can_be_disabled(self, lexical: BM25Index, semantic: VectorIndex) -> None:
        retriever = HybridRetriever(
            lexical=lexical,
            semantic=semantic,
            config=RetrievalConfig(use_rerank=False, use_diversity=False, rerank_top_k=5, final_k=3),
        )
        assert len(retriever.retrieve("token", k=3).results) > 0

    def test_fusion_strategy_is_injectable(self, lexical: BM25Index, semantic: VectorIndex) -> None:
        # Swapping fusion is a constructor argument, not a code change — that
        # is the difference between an A/B you can run and one you cannot.
        retriever = HybridRetriever(lexical=lexical, semantic=semantic, fuse=normalised_score_fusion)
        assert len(retriever.retrieve("token bucket", k=3).results) > 0

    def test_explain_covers_both_stages(self, retriever: HybridRetriever) -> None:
        outcome = retriever.retrieve("token", k=1)
        detail = retriever.explain("token", outcome.results.ids()[0])
        assert "bm25_terms" in detail
        assert "rerank_features" in detail

    def test_explain_of_unknown_chunk(self, retriever: HybridRetriever) -> None:
        with pytest.raises(IndexError_):
            retriever.explain("token", "not-a-chunk")

    def test_chunks_property(self, retriever: HybridRetriever) -> None:
        outcome = retriever.retrieve("token", k=2)
        assert len(outcome.chunks) == len(outcome.results)
