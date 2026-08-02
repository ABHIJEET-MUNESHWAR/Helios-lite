"""The application service: the use cases, wired.

This is the only place that knows the full shape of a request — retrieval,
agent loop, grounding, events, metrics and timing. Everything below it is
composable in isolation; everything above it (GraphQL, the worker, tests) talks
to this and nothing else.

The write path (``index``) and the read path (``search`` / ``ask``) are
deliberately separate methods with separate models: CQRS applied at the level
where it actually pays, which is that indexing is a batch, throughput-oriented
operation and querying is a latency-oriented one, and tuning them together means
tuning neither well.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from ..domain.agent import Agent, AgentAnswer, AgentConfig, StopReason
from ..domain.budget import Budget
from ..domain.errors import HeliosError, ValidationError
from ..domain.events import EventType
from ..domain.grounding import CitationVerifier, GroundingPolicy
from ..domain.pipeline import HybridRetriever
from ..observability.logging import get_logger
from ..observability.metrics import METRICS
from ..observability.tracing import Tracer, current_correlation_id
from .bus import InProcessEventBus, NullEventPublisher
from .dto import AnswerResult, HealthReport, IndexRequest, IndexResult, SearchResult
from .indexing import IndexingService
from .ports import LanguageModel, RepositoryReader
from .tools_builtin import ToolContext, build_registry

__all__ = ["KnowledgeService"]

_logger = get_logger("helioslite.service")

MAX_QUESTION_CHARS = 2000


@dataclass(slots=True)
class KnowledgeService:
    """Index a repository; search it; ask it questions with cited answers."""

    retriever: HybridRetriever
    indexing: IndexingService
    model: LanguageModel
    events: InProcessEventBus | NullEventPublisher = field(default_factory=NullEventPublisher)
    budget: Budget = field(default_factory=Budget)
    grounding: GroundingPolicy = field(default_factory=GroundingPolicy)
    tracer: Tracer = field(default_factory=Tracer)

    # ---------------------------------------------------------------- write

    async def index(self, reader: RepositoryReader, request: IndexRequest) -> IndexResult:
        with self.tracer.span("index", repository=request.repository):
            return await self.indexing.index(reader, request)

    # ---------------------------------------------------------------- read

    async def search(self, query: str, *, k: int | None = None) -> SearchResult:
        """Retrieval without the model. Fast, deterministic, and free.

        Exposed as its own use case rather than being an internal step, because
        it is the honest way to evaluate the retriever: the evaluation harness
        scores this, uncontaminated by whatever the model would have done with
        the results.
        """
        self._validate_query(query)
        await self.events.emit(EventType.QUERY_RECEIVED, kind="search", length=len(query))

        started = time.monotonic()
        with self.tracer.span("search"):
            outcome = self.retriever.retrieve(query, k=k)
        duration = time.monotonic() - started

        METRICS.retrieval_seconds.labels(stage="total").observe(duration)
        METRICS.retrieved_chunks.observe(len(outcome.results))
        await self.events.emit(
            EventType.RETRIEVAL_COMPLETED,
            results=len(outcome.results),
            duration_seconds=round(duration, 6),
        )
        return SearchResult.from_outcome(outcome, duration)

    async def ask(self, question: str, *, budget: Budget | None = None) -> AnswerResult:
        """The full agentic path: retrieve, reason, cite, verify."""
        self._validate_query(question)
        correlation = current_correlation_id()
        await self.events.emit(EventType.QUERY_RECEIVED, kind="ask", length=len(question))

        # A fresh context and registry per call. Sharing either across
        # concurrent requests would let one question's evidence leak into
        # another's citations — a correctness bug that only appears under load.
        context = ToolContext(retriever=self.retriever)
        registry = build_registry()
        agent = Agent(
            model=self.model,
            registry=registry,
            verifier=CitationVerifier(policy=self.grounding),
            config=AgentConfig(budget=budget or self.budget),
        )

        started = time.monotonic()
        try:
            with self.tracer.span("ask", question_chars=len(question)):
                result = await agent.run(question, context=context)
        except HeliosError as exc:
            METRICS.queries_total.labels(outcome="error").inc()
            _logger.warning("question failed", extra={"code": exc.code, "error": exc.message})
            await self.events.emit(EventType.ANSWER_REFUSED, reason=exc.code)
            raise
        duration = time.monotonic() - started

        self._record(result, duration)
        await self._publish_outcome(result, duration)
        return AnswerResult.from_agent(result, duration=duration, correlation_id=correlation)

    def explain(self, query: str, chunk_id: str) -> dict[str, object]:
        """Per-signal score breakdown for one result.

        A ranking nobody can interrogate is a ranking nobody can improve.
        """
        self._validate_query(query)
        return self.retriever.explain(query, chunk_id)

    # ---------------------------------------------------------------- ops

    async def health(self) -> HealthReport:
        chunks = self.indexing.chunk_count
        return HealthReport(
            # Liveness: the process is up and its invariants hold. An empty
            # index is not a reason to restart — it is a reason to not send
            # traffic yet, which is what `ready` says.
            healthy=True,
            ready=chunks > 0,
            indexed_chunks=chunks,
            indexed_documents=self.indexing.document_count,
            model=self.model.name,
            dependencies={
                "lexical": "ok" if self.retriever.lexical.size else "empty",
                "semantic": "ok" if self.retriever.semantic.size else "empty",
            },
        )

    # ---------------------------------------------------------------- internals

    @staticmethod
    def _validate_query(query: str) -> None:
        """Reject at the boundary, once.

        The length cap is a resource guard, not politeness: an unbounded
        question becomes an unbounded prompt, and an unbounded prompt is an
        unbounded bill.
        """
        if not query or not query.strip():
            raise ValidationError("query must not be empty")
        if len(query) > MAX_QUESTION_CHARS:
            raise ValidationError(
                "query is too long",
                length=len(query),
                maximum=MAX_QUESTION_CHARS,
            )

    def _record(self, answer: AgentAnswer, duration: float) -> None:
        trace = answer.trace
        METRICS.query_seconds.observe(duration)
        METRICS.agent_steps.observe(len(trace.steps))
        METRICS.agent_stops_total.labels(reason=str(trace.stop_reason)).inc()
        METRICS.tokens_total.labels(kind="prompt").inc(trace.usage.prompt_tokens)
        METRICS.tokens_total.labels(kind="completion").inc(trace.usage.completion_tokens)
        if trace.usage.microcents:
            METRICS.cost_microcents_total.inc(trace.usage.microcents)
        METRICS.grounded_ratio.observe(answer.grounding.supported_ratio)

        if answer.refused:
            METRICS.queries_total.labels(outcome="refused").inc()
            METRICS.grounding_total.labels(verdict="refused").inc()
        elif answer.grounded:
            METRICS.queries_total.labels(outcome="answered").inc()
            METRICS.grounding_total.labels(verdict="grounded").inc()
        else:
            # Answered but ungrounded is the dangerous quadrant — the one that
            # looks like success on a latency dashboard. It gets its own series.
            METRICS.queries_total.labels(outcome="ungrounded").inc()
            METRICS.grounding_total.labels(verdict="ungrounded").inc()

    async def _publish_outcome(self, answer: AgentAnswer, duration: float) -> None:
        trace = answer.trace
        if trace.stop_reason is StopReason.BUDGET_EXCEEDED:
            await self.events.emit(EventType.BUDGET_EXHAUSTED, steps=len(trace.steps))
        if answer.refused:
            await self.events.emit(
                EventType.ANSWER_REFUSED,
                reason=str(trace.stop_reason),
                duration_seconds=round(duration, 6),
            )
            return
        await self.events.emit(
            EventType.ANSWER_PRODUCED,
            citations=len(answer.citations),
            grounded=answer.grounded,
            steps=len(trace.steps),
            tokens=trace.usage.total_tokens,
            duration_seconds=round(duration, 6),
        )
