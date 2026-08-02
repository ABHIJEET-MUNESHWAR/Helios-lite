"""Offline evaluation: the metrics that decide whether a change was an improvement."""

from __future__ import annotations

import pytest

from helioslite.domain.documents import Chunk, Citation, Language, RankedList, ScoredChunk, Span
from helioslite.domain.errors import ValidationError
from helioslite.domain.evaluation import (
    AnswerMetrics,
    EvalCase,
    EvalOutcome,
    EvalReport,
    RetrievalMetrics,
    aggregate,
    evaluate_answer,
    evaluate_retrieval,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def _ranked(paths: list[str]) -> RankedList:
    items = tuple(
        ScoredChunk(
            chunk=Chunk(
                id=f"c{i}",
                repository="r",
                revision="HEAD",
                path=path,
                span=Span(1, 10),
                content="x",
                language=Language.PYTHON,
            ),
            score=1.0 - i / 100,
        )
        for i, path in enumerate(paths)
    )
    return RankedList.of("test", items)


def _citation(path: str) -> Citation:
    return Citation(repository="r", revision="HEAD", path=path, span=Span(1, 10), quote="x")


CASE = EvalCase(
    id="ttl",
    question="How long is a token valid?",
    relevant_paths=("src/auth.py",),
    grades=(("src/auth.py", 3), ("README.md", 1)),
    expected_substring="3600",
)


class TestRankingMetrics:
    def test_recall_at_k(self) -> None:
        assert recall_at_k(["a", "b"], {"a", "c"}, k=2) == 0.5

    def test_recall_is_one_when_everything_is_found(self) -> None:
        assert recall_at_k(["a", "b"], {"a", "b"}, k=5) == 1.0

    def test_recall_respects_the_cutoff(self) -> None:
        # A gold document at rank 20 is a document nobody will ever read.
        assert recall_at_k(["x", "y", "a"], {"a"}, k=2) == 0.0

    def test_recall_of_an_empty_gold_set_is_vacuously_one(self) -> None:
        # A case with no required files cannot fail recall. Scoring 0.0 would
        # drag the suite average down for refusal cases that behaved perfectly.
        assert recall_at_k(["a"], set(), k=5) == 1.0

    def test_precision_at_k(self) -> None:
        assert precision_at_k(["a", "x"], {"a"}, k=2) == 0.5

    def test_precision_of_an_empty_ranking(self) -> None:
        assert precision_at_k([], {"a"}, k=5) == 0.0

    def test_reciprocal_rank(self) -> None:
        assert reciprocal_rank(["x", "a"], {"a"}) == 0.5

    def test_reciprocal_rank_of_a_miss(self) -> None:
        assert reciprocal_rank(["x", "y"], {"a"}) == 0.0

    def test_ndcg_rewards_putting_the_best_first(self) -> None:
        good = ndcg_at_k(["src/auth.py", "README.md"], CASE, k=10)
        bad = ndcg_at_k(["README.md", "src/auth.py"], CASE, k=10)
        assert good > bad

    def test_ndcg_never_exceeds_one(self) -> None:
        # It did once, because duplicate chunks from the same file each scored
        # their file's gain while the ideal ranking counted it only once.
        # A metric above 1.0 is a metric nobody can reason about.
        retrieved = ["src/auth.py", "src/auth.py", "src/auth.py", "README.md"]
        assert ndcg_at_k(retrieved, CASE, k=10) <= 1.0

    def test_ndcg_of_a_perfect_ranking_is_one(self) -> None:
        assert ndcg_at_k(["src/auth.py", "README.md"], CASE, k=10) == pytest.approx(1.0)

    def test_ndcg_of_a_refusal_case_with_no_graded_paths(self) -> None:
        ungraded = EvalCase(id="u", question="q", relevant_paths=(), should_refuse=True)
        assert ndcg_at_k(["a"], ungraded, k=10) == 0.0

    def test_a_non_refusal_case_must_declare_relevant_paths(self) -> None:
        # A case with no gold set and no refusal expectation cannot be scored;
        # it would silently contribute a free 1.0 to every recall average.
        with pytest.raises(ValidationError):
            EvalCase(id="u", question="q", relevant_paths=())

    def test_a_case_needs_a_question(self) -> None:
        with pytest.raises(ValidationError):
            EvalCase(id="u", question="  ", relevant_paths=("a.py",))

    def test_ndcg_rejects_a_non_positive_k(self) -> None:
        with pytest.raises(ValidationError):
            ndcg_at_k(["a"], CASE, k=0)


class TestEvalCase:
    def test_grade_lookup(self) -> None:
        assert CASE.grade_for("src/auth.py") == 3
        assert CASE.grade_for("unknown.py") == 0


class TestEvaluateRetrieval:
    def test_computes_every_metric(self) -> None:
        metrics = evaluate_retrieval(_ranked(["src/auth.py", "README.md"]), CASE)
        assert isinstance(metrics, RetrievalMetrics)
        assert metrics.recall_at_5 == 1.0
        assert metrics.mrr == 1.0
        assert 0.0 <= metrics.ndcg_at_10 <= 1.0

    def test_a_complete_miss_scores_zero(self) -> None:
        metrics = evaluate_retrieval(_ranked(["src/other.py"]), CASE)
        assert metrics.recall_at_5 == 0.0
        assert metrics.mrr == 0.0

    def test_an_empty_ranking(self) -> None:
        metrics = evaluate_retrieval(_ranked([]), CASE)
        assert metrics.recall_at_5 == 0.0


class TestEvaluateAnswer:
    def test_a_correct_grounded_answer(self) -> None:
        metrics = evaluate_answer(
            "The TTL is 3600 seconds.",
            (_citation("src/auth.py"),),
            CASE,
            grounded=True,
            refused=False,
        )
        assert metrics.correct is True
        assert metrics.citation_precision == 1.0
        assert metrics.citation_recall == 1.0

    def test_a_missing_substring_is_incorrect(self) -> None:
        metrics = evaluate_answer(
            "The TTL is one hour.", (_citation("src/auth.py"),), CASE, grounded=True, refused=False
        )
        assert metrics.correct is False

    def test_citing_a_graded_but_non_gold_file_is_not_punished(self) -> None:
        # README.md is graded 1: genuinely relevant, just not the primary
        # answer. Counting it as a false positive told us precision was 0.50
        # when the retrieval was in fact behaving correctly.
        metrics = evaluate_answer(
            "The TTL is 3600 seconds.",
            (_citation("src/auth.py"), _citation("README.md")),
            CASE,
            grounded=True,
            refused=False,
        )
        assert metrics.citation_precision == 1.0

    def test_citing_an_irrelevant_file_lowers_precision(self) -> None:
        metrics = evaluate_answer(
            "The TTL is 3600 seconds.",
            (_citation("src/auth.py"), _citation("src/unrelated.py")),
            CASE,
            grounded=True,
            refused=False,
        )
        assert metrics.citation_precision == 0.5

    def test_citation_f1_is_the_harmonic_mean(self) -> None:
        metrics = AnswerMetrics(correct=True, grounded=True, refused=False, citation_precision=0.5, citation_recall=1.0)
        assert metrics.citation_f1 == pytest.approx(2 / 3)

    def test_citation_f1_of_zero_does_not_divide_by_zero(self) -> None:
        metrics = AnswerMetrics(
            correct=False, grounded=False, refused=False, citation_precision=0.0, citation_recall=0.0
        )
        assert metrics.citation_f1 == 0.0

    def test_a_refusal_on_an_answerable_question_is_incorrect(self) -> None:
        metrics = evaluate_answer("I cannot answer.", (), CASE, grounded=False, refused=True)
        assert metrics.correct is False

    def test_a_refusal_on_an_unanswerable_question_is_correct(self) -> None:
        # This is the behaviour the whole project is optimising for: knowing
        # when the repository does not contain the answer.
        negative = EvalCase(id="kafka", question="Which Kafka topics?", relevant_paths=(), should_refuse=True)
        metrics = evaluate_answer("I cannot answer.", (), negative, grounded=False, refused=True)
        assert metrics.correct is True

    def test_answering_an_unanswerable_question_is_incorrect(self) -> None:
        negative = EvalCase(id="kafka", question="Which Kafka topics?", relevant_paths=(), should_refuse=True)
        metrics = evaluate_answer(
            "We use the orders topic.", (_citation("src/auth.py"),), negative, grounded=True, refused=False
        )
        assert metrics.correct is False


class TestOutcomeAndReport:
    def _outcome(self, *, correct: bool, grounded: bool, refused: bool, case_id: str = "c") -> EvalOutcome:
        return EvalOutcome(
            case_id=case_id,
            retrieval=RetrievalMetrics(recall_at_5=1.0, recall_at_10=1.0, precision_at_5=0.2, mrr=1.0, ndcg_at_10=0.9),
            answer=AnswerMetrics(
                correct=correct, grounded=grounded, refused=refused, citation_precision=1.0, citation_recall=1.0
            ),
            latency_seconds=0.01,
            tokens=100,
        )

    def test_hallucination_is_an_ungrounded_non_refusal(self) -> None:
        # A refusal is not a hallucination, and neither is a grounded answer.
        # Only a confident, uncited claim is.
        assert self._outcome(correct=False, grounded=False, refused=False).hallucinated is True
        assert self._outcome(correct=False, grounded=False, refused=True).hallucinated is False
        assert self._outcome(correct=True, grounded=True, refused=False).hallucinated is False

    def test_aggregate_returns_a_report(self) -> None:
        report = aggregate([self._outcome(correct=True, grounded=True, refused=False)], label="suite")
        assert isinstance(report, EvalReport)
        assert report.size == 1
        assert report.label == "suite"

    def test_aggregate_exposes_every_headline_metric(self) -> None:
        report = aggregate([self._outcome(correct=True, grounded=True, refused=False)], label="suite")
        for key in (
            "recall@5",
            "mrr",
            "ndcg@10",
            "citation_precision",
            "citation_f1",
            "accuracy",
            "groundedness",
            "rate_refusal",
            "rate_hallucination",
            "mean_latency_seconds",
        ):
            assert key in report.metrics

    def test_groundedness_excludes_refusals(self) -> None:
        # Counting a refusal as "ungrounded" made a system that correctly
        # declined to answer look like one that was making things up.
        outcomes = [
            self._outcome(correct=True, grounded=True, refused=False, case_id="a"),
            self._outcome(correct=True, grounded=False, refused=True, case_id="b"),
        ]
        assert aggregate(outcomes, label="s").metrics["groundedness"] == 1.0

    def test_groundedness_of_an_all_refusing_run_is_one(self) -> None:
        outcomes = [self._outcome(correct=True, grounded=False, refused=True)]
        assert aggregate(outcomes, label="s").metrics["groundedness"] == 1.0

    def test_aggregate_of_nothing(self) -> None:
        assert aggregate([], label="empty").size == 0

    def test_passed_enforces_lower_bounds(self) -> None:
        report = aggregate([self._outcome(correct=True, grounded=True, refused=False)], label="s")
        ok, failures = report.passed({"recall@5": 0.5})
        assert ok is True
        assert failures == ()
        ok, failures = report.passed({"recall@5": 1.5})
        assert ok is False
        assert failures

    def test_passed_enforces_upper_bounds_for_rate_metrics(self) -> None:
        # `rate_hallucination` is a budget, not a target. Treating it as a
        # lower bound would fail the build for behaving perfectly.
        report = aggregate([self._outcome(correct=False, grounded=False, refused=False)], label="s")
        ok, _ = report.passed({"rate_hallucination": 0.1})
        assert ok is False
        clean = aggregate([self._outcome(correct=True, grounded=True, refused=False)], label="s")
        assert clean.passed({"rate_hallucination": 0.1})[0] is True

    def test_a_threshold_on_an_unmeasured_metric_fails(self) -> None:
        # A typo in a CI gate must break the build loudly. Ignoring the unknown
        # key would silently disable the check it was meant to enforce.
        report = aggregate([self._outcome(correct=True, grounded=True, refused=False)], label="s")
        ok, failures = report.passed({"not_a_metric": 9.0})
        assert ok is False
        assert "not measured" in failures[0]

    def test_render_is_human_readable(self) -> None:
        report = aggregate([self._outcome(correct=True, grounded=True, refused=False)], label="suite")
        rendered = report.render()
        assert "suite" in rendered
        assert "recall@5" in rendered
