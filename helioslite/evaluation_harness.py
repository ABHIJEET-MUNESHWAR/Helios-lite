"""The evaluation harness.

The claim this project makes is "answers are grounded in the code". That claim
is worth nothing without a way to measure it, so the harness is a first-class
component rather than a script in a folder — it runs in CI, it gates the build,
and it produces the numbers quoted in the README.

It measures two things separately, because they fail separately:

* **Retrieval** (recall@k, MRR, nDCG) — did the right code come back at all?
* **Answering** (citation precision/recall, groundedness, refusal rate) — given
  the code, was the answer built out of it?

Conflating them hides the most common failure: retrieval works, the model
ignores it, and end-to-end accuracy drops with no indication of why.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence

from .app.service import KnowledgeService
from .domain.documents import RankedList, ScoredChunk
from .domain.errors import HeliosError
from .domain.evaluation import (
    EvalCase,
    EvalOutcome,
    EvalReport,
    aggregate,
    evaluate_answer,
    evaluate_retrieval,
)
from .observability.logging import get_logger

__all__ = ["EvaluationHarness", "DEFAULT_THRESHOLDS"]

_logger = get_logger("helioslite.eval")

#: CI gates. Set from measured baselines with headroom, not from ambition: a
#: threshold that fails on a good day gets disabled within a week, and a
#: disabled gate is worse than no gate because it looks like coverage.
DEFAULT_THRESHOLDS: dict[str, float] = {
    "recall@5": 0.70,
    "mrr": 0.60,
    "ndcg@10": 0.60,
    "citation_precision": 0.70,
    "groundedness": 1.00,
    "rate_hallucination": 0.10,
}


@dataclass(slots=True)
class EvaluationHarness:
    """Runs a suite of cases against a live service."""

    service: KnowledgeService
    #: Retrieval is scored at 10 so recall@5 and recall@10 are both computable
    #: from one call — running retrieval twice per case would double the cost
    #: of the suite for no extra information.
    retrieval_k: int = 10

    async def run(self, cases: Sequence[EvalCase], *, label: str = "suite") -> EvalReport:
        outcomes: list[EvalOutcome] = []
        for case in cases:
            outcomes.append(await self._run_case(case))
        report = aggregate(tuple(outcomes), label=label)
        _logger.info(
            "evaluation complete",
            extra={"label": label, "cases": len(outcomes), **report.metrics},
        )
        return report

    async def _run_case(self, case: EvalCase) -> EvalOutcome:
        started = time.monotonic()

        search = await self.service.search(case.question, k=self.retrieval_k)
        ranked = RankedList.of(
            "harness",
            tuple(
                # The harness scores paths, not chunk objects, so a stand-in
                # chunk would be dead weight; only the path and score matter.
                ScoredChunk(chunk=_PathOnly(hit.path, hit.chunk_id), score=hit.score, source="harness")
                for hit in search.hits
            ),
        )
        retrieval = evaluate_retrieval(ranked, case)

        try:
            answer = await self.service.ask(case.question)
            answer_metrics = evaluate_answer(
                answer.answer,
                answer.citations,
                case,
                grounded=answer.grounded,
                refused=answer.refused,
            )
            tokens = answer.tokens
        except HeliosError as exc:
            # An error is not a refusal. Scoring it as one would let a broken
            # dependency masquerade as good judgement and quietly pass the gate.
            _logger.warning("case errored", extra={"case": case.id, "code": exc.code})
            answer_metrics = evaluate_answer("", (), case, grounded=False, refused=False)
            tokens = 0

        return EvalOutcome(
            case_id=case.id,
            retrieval=retrieval,
            answer=answer_metrics,
            latency_seconds=time.monotonic() - started,
            tokens=tokens,
        )


@dataclass(frozen=True, slots=True)
class _PathOnly:
    """The minimum a retrieval metric needs: a path and an id."""

    path: str
    id: str
    symbol: str | None = None
    tags: tuple[str, ...] = field(default=())
    content: str = ""
