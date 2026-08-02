"""GraphQL types and resolvers.

GraphQL rather than REST because the shape of this data is a graph and the
clients want different slices of it. A dashboard wants an answer with its
citations; an evaluation run wants the retrieval stages and per-signal scores; a
debugging session wants the full agent trace. Over REST that is either three
endpoints or one endpoint that always returns the largest payload. Here it is
one field and the client's own selection set.

Resolvers stay thin — validate, delegate to the application service, map. Any
logic that appears here is logic the worker and the tests cannot reach.
"""

from __future__ import annotations

from typing import AsyncIterator

import strawberry
from strawberry.types import Info

from ..app.dto import AnswerResult, SearchResult
from ..domain.errors import HeliosError
from ..domain.events import EventType
from ..observability.logging import get_logger
from .context import GraphQLContext

__all__ = ["schema"]

_logger = get_logger("helioslite.graphql")


# --------------------------------------------------------------------------
# Types
# --------------------------------------------------------------------------


@strawberry.type(description="A scored span of source code.")
class Hit:
    chunk_id: str
    path: str
    start_line: int
    end_line: int
    score: float
    language: str
    symbol: str | None
    snippet: str

    @strawberry.field(description="The canonical 'path:start-end' locator.")
    def locator(self) -> str:
        return f"{self.path}:{self.start_line}-{self.end_line}"


@strawberry.type(description="Per-signal contribution to a hit's score.")
class ScoreComponent:
    name: str
    value: float


@strawberry.type(description="Ranked retrieval results with stage-by-stage sizes.")
class Search:
    query: str
    hits: list[Hit]
    total_candidates: int
    duration_seconds: float

    @strawberry.field(description="How many candidates survived each stage of the funnel.")
    def stages(self) -> list[ScoreComponent]:
        return [ScoreComponent(name=key, value=float(value)) for key, value in sorted(self._stages.items())]

    _stages: strawberry.Private[dict[str, int]]


@strawberry.type(description="A verifiable reference to a span of source code.")
class CitationType:
    path: str
    start_line: int
    end_line: int
    quote: str
    repository: str
    revision: str

    @strawberry.field
    def locator(self) -> str:
        return f"{self.path}:{self.start_line}-{self.end_line}"


@strawberry.type(description="One iteration of the agent loop.")
class Step:
    index: int
    thought: str
    tool: str | None
    ok: bool
    observation: str
    duration_seconds: float


@strawberry.type(description="A cited answer, plus everything needed to audit it.")
class Answer:
    question: str
    answer: str
    citations: list[CitationType]
    grounded: bool
    refused: bool
    supported_ratio: float
    stop_reason: str
    steps: list[Step]
    evidence: list[Hit]
    duration_seconds: float
    tokens: int
    tool_calls: int
    model: str
    correlation_id: str


@strawberry.type
class IndexOutcome:
    repository: str
    revision: str
    files_indexed: int
    chunks_indexed: int
    duration_seconds: float


@strawberry.type
class Health:
    healthy: bool
    ready: bool
    indexed_chunks: int
    indexed_documents: int
    model: str


@strawberry.type(description="A domain event, for live subscribers.")
class Event:
    id: str
    type: str
    correlation_id: str
    occurred_at: float
    payload: strawberry.scalars.JSON


@strawberry.type(description="Why a chunk scored as it did.")
class Explanation:
    chunk: str
    bm25_terms: list[ScoreComponent]
    rerank_features: list[ScoreComponent]


# --------------------------------------------------------------------------
# Mappers
# --------------------------------------------------------------------------


def _to_hits(result: SearchResult) -> list[Hit]:
    return [
        Hit(
            chunk_id=hit.chunk_id,
            path=hit.path,
            start_line=hit.start_line,
            end_line=hit.end_line,
            score=hit.score,
            language=hit.language,
            symbol=hit.symbol,
            snippet=hit.snippet,
        )
        for hit in result.hits
    ]


def _to_answer(result: AnswerResult) -> Answer:
    return Answer(
        question=result.question,
        answer=result.answer,
        citations=[
            CitationType(
                path=c.path,
                start_line=c.start_line,
                end_line=c.end_line,
                quote=c.quote,
                repository=c.repository,
                revision=c.revision,
            )
            for c in result.citations
        ],
        grounded=result.grounded,
        refused=result.refused,
        supported_ratio=result.supported_ratio,
        stop_reason=result.stop_reason,
        steps=[
            Step(
                index=s.index,
                thought=s.thought,
                tool=s.tool,
                ok=s.ok,
                observation=s.observation,
                duration_seconds=s.duration_seconds,
            )
            for s in result.steps
        ],
        evidence=[
            Hit(
                chunk_id=e.chunk_id,
                path=e.path,
                start_line=e.start_line,
                end_line=e.end_line,
                score=e.score,
                language=e.language,
                symbol=e.symbol,
                snippet=e.snippet,
            )
            for e in result.evidence
        ],
        duration_seconds=result.duration_seconds,
        tokens=result.tokens,
        tool_calls=result.tool_calls,
        model=result.model,
        correlation_id=result.correlation_id,
    )


# --------------------------------------------------------------------------
# Root types
# --------------------------------------------------------------------------


@strawberry.type
class Query:
    @strawberry.field(description="Retrieve code relevant to a query. No model call, no cost.")
    async def search(self, info: Info[GraphQLContext, None], query: str, k: int | None = None) -> Search:
        context = info.context
        result = await context.service.search(query, k=k)
        return Search(
            query=result.query,
            hits=_to_hits(result),
            total_candidates=result.total_candidates,
            duration_seconds=result.duration_seconds,
            _stages=result.stages,
        )

    @strawberry.field(description="Why did this chunk rank where it did?")
    async def explain_ranking(self, info: Info[GraphQLContext, None], query: str, chunk_id: str) -> Explanation:
        detail = info.context.service.explain(query, chunk_id)
        return Explanation(
            chunk=str(detail.get("chunk", "")),
            bm25_terms=[
                ScoreComponent(name=k, value=float(v)) for k, v in sorted(dict(detail.get("bm25_terms", {})).items())
            ],
            rerank_features=[
                ScoreComponent(name=k, value=float(v))
                for k, v in sorted(dict(detail.get("rerank_features", {})).items())
            ],
        )

    @strawberry.field(description="Service and index health.")
    async def health(self, info: Info[GraphQLContext, None]) -> Health:
        report = await info.context.service.health()
        return Health(
            healthy=report.healthy,
            ready=report.ready,
            indexed_chunks=report.indexed_chunks,
            indexed_documents=report.indexed_documents,
            model=report.model,
        )


@strawberry.type
class Mutation:
    @strawberry.mutation(
        description=(
            "Ask a question about the indexed repository. Returns a cited answer, or an "
            "explicit refusal when the retrieved code does not support one."
        )
    )
    async def ask(self, info: Info[GraphQLContext, None], question: str) -> Answer:
        # HeliosError is translated to a GraphQL error by the schema-level
        # extension, so resolvers do not each need a try/except. Letting it
        # propagate here is deliberate, not an omission.
        result = await info.context.service.ask(question)
        return _to_answer(result)

    @strawberry.mutation(description="Re-index the bundled demo repository.")
    async def reindex(self, info: Info[GraphQLContext, None]) -> IndexOutcome:
        from ..adapters.synthetic import DEMO_FILES, SyntheticRepositoryReader
        from ..app.dto import IndexRequest

        reader = SyntheticRepositoryReader(files_=DEMO_FILES)
        result = await info.context.service.index(
            reader, IndexRequest(repository=reader.repository, revision=reader.revision)
        )
        return IndexOutcome(
            repository=result.repository,
            revision=result.revision,
            files_indexed=result.files_indexed,
            chunks_indexed=result.chunks_indexed,
            duration_seconds=result.duration_seconds,
        )


@strawberry.type
class Subscription:
    @strawberry.subscription(description="Live domain events. Omit `types` for everything.")
    async def events(self, info: Info[GraphQLContext, None], types: list[str] | None = None) -> AsyncIterator[Event]:
        selected: list[EventType] = []
        for raw in types or []:
            try:
                selected.append(EventType(raw))
            except ValueError as exc:
                # Fail loudly rather than silently subscribing to everything: a
                # client that typo'd its filter should learn about it now, not
                # from a flood of unexpected events.
                raise HeliosError(f"unknown event type {raw!r}") from exc

        async for envelope in info.context.events.subscribe(*selected):
            yield Event(
                id=envelope.id,
                type=str(envelope.type),
                correlation_id=envelope.correlation_id,
                occurred_at=envelope.occurred_at,
                payload=envelope.event.payload,
            )


schema = strawberry.Schema(query=Query, mutation=Mutation, subscription=Subscription)
