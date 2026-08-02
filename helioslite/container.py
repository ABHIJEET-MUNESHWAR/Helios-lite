"""The composition root.

Exactly one place in the codebase constructs concrete adapters and hands them to
the layers above. Everywhere else receives its collaborators. That is what makes
"swap Postgres for memory" or "swap the real model for the scripted one" a
configuration change here rather than an edit spread across twenty files.

The container is built once at start-up and is immutable afterwards. Lazily
constructing dependencies on first use would move configuration errors from
start-up into the first request that happens to touch them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .adapters.memory import InMemoryCache, InMemoryChunkRepository, SystemClock
from .adapters.synthetic import DEMO_FILES, ScriptedModel, SyntheticRepositoryReader
from .app.bus import InProcessEventBus
from .app.dto import IndexRequest
from .app.indexing import IndexingConfig, IndexingService
from .app.service import KnowledgeService
from .config.settings import Settings, get_settings
from .domain.analyzer import Analyzer
from .domain.budget import Budget
from .domain.chunking import ChunkingPolicy
from .domain.fusion import Reranker
from .domain.grounding import GroundingPolicy
from .domain.lexical import BM25Index
from .domain.pipeline import HybridRetriever, RetrievalConfig
from .domain.vectors import HashingEmbedder, VectorIndex
from .observability.logging import configure_logging, get_logger
from .resilience.resilience import (
    Bulkhead,
    CircuitBreaker,
    RateLimiter,
    ResiliencePolicy,
    RetryPolicy,
)

__all__ = ["Container", "build_container"]

_logger = get_logger("helioslite.container")


@dataclass(slots=True)
class Container:
    """Every long-lived object, assembled."""

    settings: Settings
    events: InProcessEventBus
    repository: InMemoryChunkRepository
    cache: InMemoryCache
    lexical: BM25Index
    semantic: VectorIndex
    retriever: HybridRetriever
    indexing: IndexingService
    service: KnowledgeService
    model_policy: ResiliencePolicy
    clock: SystemClock = field(default_factory=SystemClock)

    async def warm_up(self) -> None:
        """Index the bundled corpus when no repository is configured.

        Readiness is defined as "the index is non-empty", so a deployment with
        nothing indexed would never become ready and would never explain why.
        Seeding the demo corpus makes the service self-demonstrating on first
        boot instead.
        """
        if self.indexing.chunk_count:
            return
        reader = SyntheticRepositoryReader(files_=DEMO_FILES)
        result = await self.indexing.index(reader, IndexRequest(repository=reader.repository, revision=reader.revision))
        _logger.info(
            "seeded demo corpus",
            extra={"files": result.files_indexed, "chunks": result.chunks_indexed},
        )

    async def shutdown(self) -> None:
        await self.events.close()


def build_container(settings: Settings | None = None) -> Container:
    """Wire everything from configuration."""
    resolved = settings or get_settings()
    configure_logging(level=resolved.log_level, service=resolved.service_name)

    events = InProcessEventBus()
    repository = InMemoryChunkRepository()
    cache = InMemoryCache(default_ttl=resolved.cache_ttl_seconds)

    analyzer = Analyzer()
    lexical = BM25Index(analyzer=analyzer)
    semantic = VectorIndex(embedder=HashingEmbedder(dimensions_=resolved.embedding_dimensions, analyzer=analyzer))

    retriever = HybridRetriever(
        lexical=lexical,
        semantic=semantic,
        config=RetrievalConfig(
            candidates_per_retriever=resolved.candidates_per_retriever,
            fusion_top_k=resolved.fusion_top_k,
            rerank_top_k=resolved.rerank_top_k,
            final_k=resolved.final_k,
            diversity=resolved.diversity,
        ),
        reranker=Reranker(analyzer=analyzer),
    )

    indexing = IndexingService(
        lexical=lexical,
        semantic=semantic,
        repository=repository,
        events=events,
        config=IndexingConfig(
            workers=resolved.index_workers,
            batch_size=resolved.index_batch_size,
            max_file_bytes=resolved.max_file_bytes,
            policy=ChunkingPolicy(
                max_lines=resolved.chunk_max_lines,
                min_lines=resolved.chunk_min_lines,
                overlap_lines=resolved.chunk_overlap_lines,
            ),
        ),
    )

    # One policy object per dependency. Sharing one across the model provider
    # and the database would let a database outage open the model's circuit.
    model_policy = ResiliencePolicy(
        name="model",
        timeout_seconds=resolved.upstream_timeout_seconds,
        retry=RetryPolicy(
            attempts=resolved.retry_attempts,
            base_delay=resolved.retry_base_delay,
            max_delay=resolved.retry_max_delay,
        ),
        breaker=CircuitBreaker(
            failure_threshold=resolved.circuit_failure_threshold,
            reset_after=resolved.circuit_reset_seconds,
        ),
        limiter=RateLimiter(
            rate_per_second=resolved.rate_limit_per_second,
            burst=resolved.rate_limit_burst,
        ),
        bulkhead=Bulkhead(limit=resolved.bulkhead_limit, queue_limit=resolved.bulkhead_queue_limit),
    )

    model = _build_model(resolved, model_policy)

    service = KnowledgeService(
        retriever=retriever,
        indexing=indexing,
        model=model,
        events=events,
        budget=Budget(
            max_steps=resolved.agent_max_steps,
            max_tool_calls=resolved.agent_max_tool_calls,
            max_prompt_tokens=resolved.agent_max_prompt_tokens,
            max_completion_tokens=resolved.agent_max_completion_tokens,
            max_seconds=resolved.agent_max_seconds,
        ),
        grounding=GroundingPolicy(
            min_supported_ratio=resolved.min_supported_ratio,
            refuse_when_ungrounded=resolved.refuse_when_ungrounded,
        ),
    )

    _logger.info("container built", extra={"config": resolved.redacted()})

    return Container(
        settings=resolved,
        events=events,
        repository=repository,
        cache=cache,
        lexical=lexical,
        semantic=semantic,
        retriever=retriever,
        indexing=indexing,
        service=service,
        model_policy=model_policy,
    )


def _build_model(settings: Settings, policy: ResiliencePolicy):
    """Choose the model adapter.

    The import is local so that a deployment running the scripted model never
    loads the HTTP client — and, more usefully, so the test suite cannot
    accidentally acquire a code path that would make a network call.
    """
    if settings.uses_scripted_model:
        return ScriptedModel()

    from .adapters.llm.model import HttpLanguageModel

    return HttpLanguageModel(
        base_url=settings.model_base_url,
        api_key=settings.model_api_key,
        model_name=settings.model_name,
        temperature=settings.model_temperature,
        policy=policy,
    )
