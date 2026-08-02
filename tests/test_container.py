"""Composition root.

The container is the one place allowed to know about both configuration and
concrete adapters; everything downstream depends on protocols. These tests
mostly guard that boundary.
"""

from __future__ import annotations

from helioslite.adapters.memory import InMemoryChunkRepository
from helioslite.adapters.synthetic import ScriptedModel
from helioslite.config.settings import Settings
from helioslite.container import build_container


class TestWiring:
    def test_builds_from_defaults(self) -> None:
        container = build_container(Settings())
        assert container.service is not None

    def test_settings_flow_into_the_retrieval_funnel(self) -> None:
        # Configuration that is loaded but not wired is the worst kind: it
        # looks tunable and is not.
        container = build_container(Settings(final_k=5, rerank_top_k=10, fusion_top_k=20))
        assert container.retriever.config.final_k == 5

    def test_settings_flow_into_chunking(self) -> None:
        container = build_container(Settings(chunk_max_lines=42))
        assert container.indexing.config.policy.max_lines == 42

    def test_settings_flow_into_the_agent_budget(self) -> None:
        container = build_container(Settings(agent_max_steps=3))
        assert container.service.budget.max_steps == 3

    def test_settings_flow_into_the_grounding_policy(self) -> None:
        container = build_container(Settings(min_supported_ratio=0.9))
        assert container.service.grounding.min_supported_ratio == 0.9

    def test_settings_flow_into_the_resilience_policy(self) -> None:
        container = build_container(Settings(retry_attempts=7, upstream_timeout_seconds=3.5))
        assert container.model_policy.retry.attempts == 7
        assert container.model_policy.timeout_seconds == 3.5

    def test_embedding_dimensions_are_honoured(self) -> None:
        # A dimension mismatch between the embedder and the index is a silent
        # correctness failure, not a crash.
        container = build_container(Settings(embedding_dimensions=64))
        assert container.semantic.embedder.dimensions == 64

    def test_the_retriever_shares_the_indexes_with_the_indexer(self) -> None:
        # Two separate index instances would mean indexing writes to one and
        # search reads from the other — an empty corpus that reports success.
        container = build_container(Settings())
        assert container.retriever.lexical is container.indexing.lexical
        assert container.retriever.semantic is container.indexing.semantic


class TestModelSelection:
    def test_no_provider_yields_the_scripted_model(self) -> None:
        # The service must be fully usable with no credentials at all, or the
        # demo and the test suite both need a paid account.
        container = build_container(Settings(model_provider=""))
        assert isinstance(container.service.model, ScriptedModel)

    def test_a_provider_yields_the_http_model(self) -> None:
        from helioslite.adapters.llm.model import HttpLanguageModel

        container = build_container(
            Settings(model_provider="openai", model_api_key="sk-test", model_name="gpt-4o-mini")
        )
        assert isinstance(container.service.model, HttpLanguageModel)

    def test_the_http_model_receives_the_resilience_policy(self) -> None:
        # An unguarded model call is an unbounded one: no timeout, no retry
        # ceiling, no circuit breaker between a provider outage and every user.
        container = build_container(Settings(model_provider="openai", model_api_key="k"))
        assert container.service.model.policy is container.model_policy


class TestStorageSelection:
    def test_defaults_to_in_memory_storage(self) -> None:
        container = build_container(Settings(database_url=""))
        assert isinstance(container.repository, InMemoryChunkRepository)


class TestLifecycle:
    async def test_warm_up_populates_the_index(self) -> None:
        # Serving traffic against an empty index is how a deploy ships
        # confident refusals to every user for its first minute.
        container = build_container(Settings())
        await container.warm_up()
        assert container.indexing.chunk_count > 0

    async def test_warm_up_is_idempotent(self) -> None:
        container = build_container(Settings())
        await container.warm_up()
        first = container.indexing.chunk_count
        await container.warm_up()
        assert container.indexing.chunk_count == first

    async def test_shutdown_is_safe_without_warm_up(self) -> None:
        # Shutdown runs on the failure path too, including when start-up died
        # partway through.
        await build_container(Settings()).shutdown()

    async def test_shutdown_closes_the_event_bus(self) -> None:
        container = build_container(Settings())
        await container.warm_up()
        await container.shutdown()
        assert container.events.subscriber_count == 0

    async def test_the_service_answers_after_warm_up(self) -> None:
        container = build_container(Settings())
        await container.warm_up()
        result = await container.service.ask("How long is an issued token valid for?")
        assert result.grounded is True
        await container.shutdown()
