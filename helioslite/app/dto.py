"""Data transfer objects: the application's boundary vocabulary.

Separate from the domain types on purpose. The domain's ``Chunk`` carries
content hashes, tags and language metadata that no API consumer wants; a
``SearchHit`` carries exactly what a caller needs and nothing that would leak an
internal representation into a published contract. When the domain model
changes shape, the mapping breaks here — loudly, in one file — instead of
silently changing the API.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..domain.agent import AgentAnswer
from ..domain.documents import Chunk, Citation, RankedList
from ..domain.evaluation import EvalReport
from ..domain.grounding import GroundingReport
from ..domain.pipeline import RetrievalOutcome

__all__ = [
    "IndexRequest",
    "IndexResult",
    "SearchHit",
    "SearchResult",
    "CitationView",
    "AnswerResult",
    "StepView",
    "HealthReport",
    "EvaluationResult",
]


@dataclass(frozen=True, slots=True)
class IndexRequest:
    repository: str
    revision: str = "HEAD"
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    replace: bool = True


@dataclass(frozen=True, slots=True)
class IndexResult:
    repository: str
    revision: str
    files_indexed: int
    chunks_indexed: int
    duration_seconds: float
    skipped: tuple[str, ...] = ()

    @property
    def chunks_per_file(self) -> float:
        return self.chunks_indexed / self.files_indexed if self.files_indexed else 0.0


@dataclass(frozen=True, slots=True)
class SearchHit:
    chunk_id: str
    path: str
    start_line: int
    end_line: int
    score: float
    language: str
    symbol: str | None
    snippet: str
    #: Per-signal contributions. Returned rather than logged because "why is
    #: this result here?" is the first question anyone asks of a ranker.
    components: tuple[tuple[str, float], ...] = ()

    @property
    def locator(self) -> str:
        return f"{self.path}:{self.start_line}-{self.end_line}"

    @classmethod
    def from_chunk(cls, chunk: Chunk, score: float, components: tuple[tuple[str, float], ...] = ()) -> SearchHit:
        return cls(
            chunk_id=chunk.id,
            path=chunk.path,
            start_line=chunk.span.start_line,
            end_line=chunk.span.end_line,
            score=round(score, 6),
            language=str(chunk.language),
            symbol=chunk.symbol,
            snippet=chunk.content,
            components=components,
        )


@dataclass(frozen=True, slots=True)
class SearchResult:
    query: str
    hits: tuple[SearchHit, ...]
    total_candidates: int
    duration_seconds: float
    stages: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_outcome(cls, outcome: RetrievalOutcome, duration: float) -> SearchResult:
        stages = outcome.stage_sizes()
        return cls(
            query=outcome.query,
            hits=tuple(SearchHit.from_chunk(item.chunk, item.score, item.components) for item in outcome.results.items),
            total_candidates=stages.get("lexical", 0) + stages.get("semantic", 0),
            duration_seconds=round(duration, 6),
            stages=stages,
        )


@dataclass(frozen=True, slots=True)
class CitationView:
    path: str
    start_line: int
    end_line: int
    quote: str
    repository: str = "local"
    revision: str = "HEAD"

    @property
    def locator(self) -> str:
        return f"{self.path}:{self.start_line}-{self.end_line}"

    @classmethod
    def of(cls, citation: Citation) -> CitationView:
        return cls(
            path=citation.path,
            start_line=citation.span.start_line,
            end_line=citation.span.end_line,
            quote=citation.quote,
            repository=citation.repository,
            revision=citation.revision,
        )


@dataclass(frozen=True, slots=True)
class StepView:
    index: int
    thought: str
    tool: str | None
    arguments: dict[str, Any]
    ok: bool
    observation: str
    duration_seconds: float


@dataclass(frozen=True, slots=True)
class AnswerResult:
    """What an answered question looks like leaving the application.

    ``refused`` is a first-class field, not an error. A refusal is a correct,
    successful outcome when the evidence does not support an answer, and
    modelling it as an exception would push callers into treating the system's
    best behaviour as a failure.
    """

    question: str
    answer: str
    citations: tuple[CitationView, ...]
    grounded: bool
    refused: bool
    supported_ratio: float
    stop_reason: str
    steps: tuple[StepView, ...]
    evidence: tuple[SearchHit, ...]
    duration_seconds: float
    tokens: int
    tool_calls: int
    model: str
    correlation_id: str = ""

    @classmethod
    def from_agent(
        cls,
        result: AgentAnswer,
        *,
        duration: float,
        correlation_id: str = "",
    ) -> AnswerResult:
        trace = result.trace
        return cls(
            question=result.question,
            answer=result.answer,
            citations=tuple(CitationView.of(c) for c in result.citations),
            grounded=result.grounded,
            refused=result.refused,
            supported_ratio=round(result.grounding.supported_ratio, 4),
            stop_reason=str(trace.stop_reason),
            steps=tuple(
                StepView(
                    index=step.index,
                    thought=step.thought,
                    tool=step.call.name if step.call else None,
                    arguments=dict(step.call.arguments) if step.call else {},
                    ok=step.result.ok if step.result else True,
                    observation=step.result.content if step.result else (step.answer or ""),
                    duration_seconds=round(step.result.duration_seconds, 6) if step.result else 0.0,
                )
                for step in trace.steps
            ),
            evidence=tuple(SearchHit.from_chunk(chunk, 0.0) for chunk in result.evidence),
            duration_seconds=round(duration, 6),
            tokens=trace.usage.total_tokens,
            tool_calls=len(trace.tool_calls),
            model=trace.model,
            correlation_id=correlation_id,
        )


@dataclass(frozen=True, slots=True)
class HealthReport:
    """Readiness detail.

    ``ready`` and ``healthy`` are distinct because Kubernetes asks two different
    questions. Liveness asks "should you be restarted?"; readiness asks "should
    you receive traffic?". Conflating them turns a cold index into a restart
    loop.
    """

    healthy: bool
    ready: bool
    indexed_chunks: int
    indexed_documents: int
    model: str
    dependencies: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "healthy": self.healthy,
            "ready": self.ready,
            "indexed_chunks": self.indexed_chunks,
            "indexed_documents": self.indexed_documents,
            "model": self.model,
            "dependencies": dict(self.dependencies),
        }


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    label: str
    cases: int
    metrics: dict[str, float]
    passed: bool
    failures: tuple[str, ...] = ()

    @classmethod
    def of(cls, report: EvalReport, thresholds: dict[str, float]) -> EvaluationResult:
        passed, failures = report.passed(thresholds)
        return cls(
            label=report.label,
            cases=report.size,
            metrics=dict(report.metrics),
            passed=passed,
            failures=tuple(failures),
        )


def grounding_summary(report: GroundingReport) -> dict[str, Any]:
    return report.as_dict()


def ranked_to_hits(ranked: RankedList) -> tuple[SearchHit, ...]:
    return tuple(SearchHit.from_chunk(item.chunk, item.score, item.components) for item in ranked.items)
