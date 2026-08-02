"""Offline evaluation.

The premise: **a retrieval-augmented system that is not measured is not
engineered.** Ranking changes feel like improvements far more often than they
are, and the only way to tell is a fixed question set, a fixed corpus and a
number that moves.

Two families of metric, measuring different things:

*Retrieval* — recall@k, precision@k, MRR, nDCG@k. These say whether the right
evidence was surfaced at all. Nothing downstream can recover from a failure
here.

*Answer* — citation precision/recall, groundedness, refusal rate. These say
whether the system used the evidence honestly. A system can retrieve perfectly
and still cite the wrong lines.

The most important number in the report is **hallucination rate**, and the
second most important is **refusal rate**, because they trade against each
other: a system can drive hallucination to zero by refusing everything. Both
are always reported together for exactly that reason.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

from .documents import Citation, RankedList
from .errors import ValidationError

__all__ = [
    "EvalCase",
    "RetrievalMetrics",
    "AnswerMetrics",
    "EvalOutcome",
    "EvalReport",
    "recall_at_k",
    "precision_at_k",
    "reciprocal_rank",
    "ndcg_at_k",
    "evaluate_retrieval",
    "evaluate_answer",
    "aggregate",
]


@dataclass(frozen=True, slots=True)
class EvalCase:
    """One labelled question.

    ``relevant_paths`` is deliberately path-based rather than chunk-id based:
    chunk ids change whenever the chunking policy changes, which would
    invalidate the entire gold set every time the chunker is tuned — precisely
    when the evaluation is most needed.
    """

    id: str
    question: str
    relevant_paths: tuple[str, ...]
    #: Optional per-path graded relevance for nDCG. Missing paths score 1.
    grades: tuple[tuple[str, float], ...] = ()
    #: A substring the answer must contain, when there is a single right answer.
    expected_substring: str | None = None
    #: Cases where refusing is the *correct* behaviour. A gold set without
    #: these cannot detect a system that has learned to answer everything.
    should_refuse: bool = False
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.question.strip():
            raise ValidationError("evaluation case question must not be empty", case=self.id)
        if not self.relevant_paths and not self.should_refuse:
            raise ValidationError("a non-refusal case needs at least one relevant path", case=self.id)

    def grade_for(self, path: str) -> float:
        for known, grade in self.grades:
            if known == path:
                return grade
        return 1.0 if path in self.relevant_paths else 0.0


def recall_at_k(retrieved_paths: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of relevant files that appear in the top ``k``.

    Path-level, deduplicated: three chunks from the right file count once.
    Counting them three times would let a chunker that splits finely
    manufacture recall.
    """
    gold = set(relevant)
    if not gold:
        return 1.0
    found = set(retrieved_paths[:k]) & gold
    return len(found) / len(gold)


def precision_at_k(retrieved_paths: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of the top ``k`` that are relevant."""
    if k <= 0:
        raise ValidationError("k must be positive", k=k)
    window = retrieved_paths[:k]
    if not window:
        return 0.0
    gold = set(relevant)
    return sum(1 for path in window if path in gold) / len(window)


def reciprocal_rank(retrieved_paths: Sequence[str], relevant: Iterable[str]) -> float:
    """1/rank of the first relevant result; 0 if none.

    Rewards putting the answer first rather than merely somewhere, which is
    what matters when a limited context window means only the top few results
    reach the model.
    """
    gold = set(relevant)
    for index, path in enumerate(retrieved_paths, start=1):
        if path in gold:
            return 1.0 / index
    return 0.0


def ndcg_at_k(retrieved_paths: Sequence[str], case: EvalCase, k: int) -> float:
    """Normalised discounted cumulative gain.

    The only metric here that uses graded relevance — useful when one file is
    the answer and another is merely related, a distinction recall cannot make.

    Two details that are easy to get wrong and produce a nonsensical score
    above 1.0:

    * **Retrieved paths are de-duplicated first.** Retrieval returns *chunks*,
      and several chunks routinely come from one file. Counting that file's
      gain once per chunk rewards a system for fragmenting its own index.
    * **The ideal ranking is built from every graded path**, not just
      ``relevant_paths``. A path graded 1 for context but absent from the gold
      set still contributes gain to the DCG, so excluding it from the ideal
      makes the denominator too small.
    """
    if k <= 0:
        raise ValidationError("k must be positive", k=k)

    seen: dict[str, None] = {}
    for path in retrieved_paths:
        seen.setdefault(path, None)
    unique = list(seen)[:k]

    gains = [case.grade_for(path) for path in unique]
    dcg = sum(gain / math.log2(index + 1) for index, gain in enumerate(gains, start=1))

    graded = {path for path, _ in case.grades} | set(case.relevant_paths)
    ideal_grades = sorted((case.grade_for(path) for path in graded), reverse=True)[:k]
    idcg = sum(gain / math.log2(index + 1) for index, gain in enumerate(ideal_grades, start=1))
    return dcg / idcg if idcg > 0 else 0.0


@dataclass(frozen=True, slots=True)
class RetrievalMetrics:
    recall_at_5: float = 0.0
    recall_at_10: float = 0.0
    precision_at_5: float = 0.0
    mrr: float = 0.0
    ndcg_at_10: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "recall@5": round(self.recall_at_5, 4),
            "recall@10": round(self.recall_at_10, 4),
            "precision@5": round(self.precision_at_5, 4),
            "mrr": round(self.mrr, 4),
            "ndcg@10": round(self.ndcg_at_10, 4),
        }


@dataclass(frozen=True, slots=True)
class AnswerMetrics:
    citation_precision: float = 0.0
    citation_recall: float = 0.0
    grounded: bool = False
    refused: bool = False
    correct: bool = False

    @property
    def citation_f1(self) -> float:
        total = self.citation_precision + self.citation_recall
        return 0.0 if total == 0 else 2 * self.citation_precision * self.citation_recall / total

    def as_dict(self) -> dict[str, float | bool]:
        return {
            "citation_precision": round(self.citation_precision, 4),
            "citation_recall": round(self.citation_recall, 4),
            "citation_f1": round(self.citation_f1, 4),
            "grounded": self.grounded,
            "refused": self.refused,
            "correct": self.correct,
        }


@dataclass(frozen=True, slots=True)
class EvalOutcome:
    """The result for one case."""

    case_id: str
    retrieval: RetrievalMetrics
    answer: AnswerMetrics
    latency_seconds: float = 0.0
    tokens: int = 0

    @property
    def hallucinated(self) -> bool:
        """Answered, not grounded, not refused. The failure that matters."""
        return not self.answer.refused and not self.answer.grounded


def evaluate_retrieval(ranked: RankedList, case: EvalCase) -> RetrievalMetrics:
    """Score one ranked list against one case.

    Chunks are collapsed to paths *preserving order*, so a file whose best
    chunk ranks third is treated as ranking third.
    """
    seen: list[str] = []
    for item in ranked.items:
        if item.chunk.path not in seen:
            seen.append(item.chunk.path)

    return RetrievalMetrics(
        recall_at_5=recall_at_k(seen, case.relevant_paths, 5),
        recall_at_10=recall_at_k(seen, case.relevant_paths, 10),
        precision_at_5=precision_at_k(seen, case.relevant_paths, 5),
        mrr=reciprocal_rank(seen, case.relevant_paths),
        ndcg_at_10=ndcg_at_k(seen, case, 10),
    )


def evaluate_answer(
    answer_text: str,
    citations: Sequence[Citation],
    case: EvalCase,
    *,
    grounded: bool,
    refused: bool,
) -> AnswerMetrics:
    """Score one answer.

    Correctness is substring-based when the case declares an expectation.
    Crude, and honestly so: an LLM-as-judge would be more flexible and would
    reintroduce exactly the nondeterminism this harness exists to eliminate.
    """
    cited_paths = {citation.path for citation in citations}
    gold = set(case.relevant_paths)
    # Precision credits any path the case graded above zero, not just the gold
    # set. A file graded 1 is relevant by the case's own definition, and
    # penalising a citation to it would mean the grades and the gold set
    # disagree about what "relevant" means. Recall stays measured against the
    # gold set: those are the files an answer is *required* to reach.
    acceptable = gold | {path for path, grade in case.grades if grade > 0}

    precision = len(cited_paths & acceptable) / len(cited_paths) if cited_paths else 0.0
    recall = len(cited_paths & gold) / len(gold) if gold else 1.0

    if case.should_refuse:
        # For a refusal case, refusing *is* the correct answer, and citation
        # metrics are meaningless.
        return AnswerMetrics(
            citation_precision=1.0 if refused else 0.0,
            citation_recall=1.0 if refused else 0.0,
            grounded=grounded,
            refused=refused,
            correct=refused,
        )

    correct = not refused
    if case.expected_substring:
        correct = correct and case.expected_substring.lower() in answer_text.lower()

    return AnswerMetrics(
        citation_precision=precision,
        citation_recall=recall,
        grounded=grounded,
        refused=refused,
        correct=correct,
    )


@dataclass(frozen=True, slots=True)
class EvalReport:
    """Aggregate over a run of the gold set."""

    outcomes: tuple[EvalOutcome, ...] = ()
    label: str = "default"
    metrics: Mapping[str, float] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return len(self.outcomes)

    def passed(self, thresholds: Mapping[str, float]) -> tuple[bool, tuple[str, ...]]:
        """Gate a build on measured quality.

        Metrics whose names start with ``rate_`` or contain ``hallucination``
        are treated as upper bounds; everything else is a lower bound. That one
        convention avoids a second configuration structure declaring the
        direction of every metric.
        """
        failures: list[str] = []
        for name, threshold in thresholds.items():
            actual = self.metrics.get(name)
            if actual is None:
                failures.append(f"{name}: not measured")
                continue
            upper = name.startswith("rate_") or "hallucination" in name or "refus" in name
            if upper and actual > threshold:
                failures.append(f"{name}: {actual:.4f} > {threshold:.4f}")
            elif not upper and actual < threshold:
                failures.append(f"{name}: {actual:.4f} < {threshold:.4f}")
        return not failures, tuple(failures)

    def render(self) -> str:
        lines = [f"Evaluation: {self.label} ({self.size} cases)", "-" * 48]
        for name, value in sorted(self.metrics.items()):
            lines.append(f"{name:<28} {value:>10.4f}")
        return "\n".join(lines)


def aggregate(outcomes: Sequence[EvalOutcome], *, label: str = "default") -> EvalReport:
    """Mean every metric across cases.

    A macro-average — every case counts equally, regardless of how many
    relevant files it has. A micro-average would let a single case with twenty
    gold files dominate the score.
    """
    if not outcomes:
        return EvalReport(outcomes=(), label=label, metrics={})

    n = len(outcomes)
    metrics = {
        "recall@5": sum(o.retrieval.recall_at_5 for o in outcomes) / n,
        "recall@10": sum(o.retrieval.recall_at_10 for o in outcomes) / n,
        "precision@5": sum(o.retrieval.precision_at_5 for o in outcomes) / n,
        "mrr": sum(o.retrieval.mrr for o in outcomes) / n,
        "ndcg@10": sum(o.retrieval.ndcg_at_10 for o in outcomes) / n,
        "citation_precision": sum(o.answer.citation_precision for o in outcomes) / n,
        "citation_recall": sum(o.answer.citation_recall for o in outcomes) / n,
        "citation_f1": sum(o.answer.citation_f1 for o in outcomes) / n,
        "accuracy": sum(1 for o in outcomes if o.answer.correct) / n,
        # Named without the ``rate_`` prefix on purpose: the threshold
        # convention reads that prefix as "upper bound", and groundedness is
        # the one proportion here that must be driven *up*.
        #
        # Denominator is the *answered* cases, not all of them. A refusal is
        # not an ungrounded answer, and counting it as one would mean the way
        # to improve this number is to answer more questions recklessly —
        # exactly the behaviour the metric exists to discourage.
        "groundedness": _groundedness(outcomes),
        "rate_refusal": sum(1 for o in outcomes if o.answer.refused) / n,
        "rate_hallucination": sum(1 for o in outcomes if o.hallucinated) / n,
        "mean_latency_seconds": sum(o.latency_seconds for o in outcomes) / n,
        "mean_tokens": sum(o.tokens for o in outcomes) / n,
    }
    return EvalReport(outcomes=tuple(outcomes), label=label, metrics=metrics)


def _groundedness(outcomes: Sequence[EvalOutcome]) -> float:
    """Grounded answers as a fraction of answers actually given.

    Vacuously 1.0 when everything was refused: a system that answers nothing
    has told no lies. That is not a loophole, because ``rate_refusal`` is
    gated separately — refusing everything fails that threshold instead.
    """
    answered = [o for o in outcomes if not o.answer.refused]
    if not answered:
        return 1.0
    return sum(1 for o in answered if o.answer.grounded) / len(answered)
