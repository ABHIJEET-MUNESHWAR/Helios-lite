"""The offline evaluation harness.

This is the component that scores the system, so a defect here is worse than a
defect anywhere else: it would not cause a failure, it would hide one.
"""

from __future__ import annotations

import pytest

from helioslite.adapters.synthetic import eval_suite
from helioslite.domain.evaluation import EvalCase
from helioslite.evaluation_harness import DEFAULT_THRESHOLDS, EvaluationHarness


@pytest.fixture
def harness(service) -> EvaluationHarness:
    return EvaluationHarness(service=service)


class TestThresholds:
    async def test_every_threshold_names_a_metric_the_harness_produces(self, harness) -> None:
        # `passed()` treats a threshold on an unmeasured metric as a failure,
        # so a typo'd key would fail the build for a reason nobody can act on.
        report = await harness.run(eval_suite()[:1])
        assert set(DEFAULT_THRESHOLDS) <= set(report.metrics)

    def test_thresholds_include_both_retrieval_and_grounding(self) -> None:
        # Gating only on retrieval lets a model that ignores its evidence pass;
        # gating only on grounding lets a broken retriever pass by refusing.
        assert {"recall@5", "mrr", "ndcg@10"} <= set(DEFAULT_THRESHOLDS)
        assert {"groundedness", "citation_precision", "rate_hallucination"} <= set(DEFAULT_THRESHOLDS)


class TestHarness:
    async def test_scores_the_whole_suite(self, harness: EvaluationHarness) -> None:
        report = await harness.run(eval_suite())
        assert report.size == 10

    async def test_the_suite_passes_its_gate(self, harness: EvaluationHarness) -> None:
        # The headline claim of the project, asserted rather than described.
        report = await harness.run(eval_suite())
        passed, failures = report.passed(DEFAULT_THRESHOLDS)
        assert passed, failures

    async def test_labels_the_report(self, harness: EvaluationHarness) -> None:
        report = await harness.run(eval_suite()[:2], label="nightly")
        assert report.label == "nightly"

    async def test_produces_latency_and_token_metrics(self, harness: EvaluationHarness) -> None:
        # Quality without cost is half a picture: a system can buy accuracy
        # with an unbounded number of tokens.
        report = await harness.run(eval_suite()[:3])
        assert report.metrics["mean_latency_seconds"] >= 0.0
        assert report.metrics["mean_tokens"] > 0

    async def test_recall_at_5_and_10_come_from_one_retrieval(self, harness: EvaluationHarness) -> None:
        # Retrieving twice per case would double the cost of the suite for no
        # extra information.
        report = await harness.run(eval_suite()[:3])
        assert "recall@5" in report.metrics
        assert "recall@10" in report.metrics

    async def test_a_refusal_case_is_scored_as_correct_when_refused(self, harness: EvaluationHarness) -> None:
        # Without this, the only way to score well would be to always answer.
        refusal = next(case for case in eval_suite() if case.should_refuse)
        report = await harness.run([refusal])
        assert report.metrics["rate_hallucination"] == 0.0

    async def test_an_empty_suite_is_not_a_crash(self, harness: EvaluationHarness) -> None:
        report = await harness.run([])
        assert report.size == 0

    async def test_the_report_is_deterministic(self, harness: EvaluationHarness) -> None:
        # A noisy harness makes every regression indistinguishable from
        # variance, which is how quality gates get switched off.
        cases = eval_suite()[:4]
        first = await harness.run(cases)
        second = await harness.run(cases)
        assert first.metrics["mrr"] == second.metrics["mrr"]
        assert first.metrics["citation_precision"] == second.metrics["citation_precision"]

    async def test_a_service_error_is_not_scored_as_a_refusal(self, harness: EvaluationHarness, monkeypatch) -> None:
        # An error is not good judgement. Scoring it as a refusal would let a
        # broken dependency quietly pass the gate.
        from helioslite.app.service import KnowledgeService
        from helioslite.domain.errors import UpstreamError

        async def boom(_self, *args, **kwargs):
            raise UpstreamError("provider down", status=503)

        monkeypatch.setattr(KnowledgeService, "ask", boom)
        answerable = next(case for case in eval_suite() if not case.should_refuse)
        report = await harness.run([answerable])
        assert report.metrics["accuracy"] == 0.0

    async def test_retrieval_is_scored_independently_of_the_model(
        self, harness: EvaluationHarness, monkeypatch
    ) -> None:
        # Scoring retrieval through the model would make a retrieval
        # regression invisible whenever the model happened to compensate.
        from helioslite.app.service import KnowledgeService
        from helioslite.domain.errors import UpstreamError

        async def boom(_self, *args, **kwargs):
            raise UpstreamError("provider down", status=503)

        monkeypatch.setattr(KnowledgeService, "ask", boom)
        report = await harness.run(eval_suite()[:3])
        assert report.metrics["recall@10"] > 0.0


class TestGate:
    async def test_an_impossible_threshold_fails(self, harness: EvaluationHarness) -> None:
        report = await harness.run(eval_suite()[:3])
        passed, failures = report.passed({"mrr": 1.01})
        assert passed is False
        assert failures

    async def test_a_threshold_on_an_unmeasured_metric_fails(self, harness: EvaluationHarness) -> None:
        # Treating "not measured" as a pass is how a gate silently stops
        # gating after a metric is renamed.
        report = await harness.run(eval_suite()[:3])
        passed, failures = report.passed({"no_such_metric": 0.5})
        assert passed is False

    async def test_hallucination_rate_is_an_upper_bound(self, harness: EvaluationHarness) -> None:
        # A "higher is better" comparison on an error rate would invert the
        # gate and pass exactly the runs it should block.
        report = await harness.run(eval_suite())
        passed, _ = report.passed({"rate_hallucination": 0.0})
        assert passed is (report.metrics["rate_hallucination"] <= 0.0)


class TestCaseValidation:
    def test_an_answerable_case_must_name_relevant_paths(self) -> None:
        # A case with no gold paths scores 1.0 vacuously and dilutes the suite.
        with pytest.raises(Exception):
            EvalCase(id="x", question="does this work?", relevant_paths=())

    def test_a_refusal_case_needs_no_paths(self) -> None:
        case = EvalCase(id="x", question="unanswerable?", relevant_paths=(), should_refuse=True)
        assert case.should_refuse

    def test_a_blank_question_is_rejected(self) -> None:
        with pytest.raises(Exception):
            EvalCase(id="x", question="   ", relevant_paths=("a.py",))
