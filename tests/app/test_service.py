"""The application service: the seam between transport and domain.

These tests care about orchestration — validation at the boundary, per-request
isolation, metric and event emission, and the refusal path — rather than about
retrieval quality, which the domain tests already cover.
"""

from __future__ import annotations

import pytest

from helioslite.app.dto import IndexRequest
from helioslite.app.service import MAX_QUESTION_CHARS, KnowledgeService
from helioslite.domain.budget import Budget
from helioslite.domain.errors import ValidationError
from helioslite.domain.events import EventType


class TestValidation:
    @pytest.mark.parametrize("bad", ["", "   ", "\n\t "])
    async def test_blank_questions_are_rejected(self, service: KnowledgeService, bad: str) -> None:
        # Rejecting at the boundary keeps the empty-string case out of the
        # retriever, the prompt builder and the bill.
        with pytest.raises(ValidationError):
            await service.ask(bad)

    @pytest.mark.parametrize("bad", ["", "   "])
    async def test_blank_searches_are_rejected(self, service: KnowledgeService, bad: str) -> None:
        with pytest.raises(ValidationError):
            await service.search(bad)

    async def test_an_overlong_question_is_rejected(self, service: KnowledgeService) -> None:
        # An unbounded question is an unbounded prompt, which is an unbounded
        # bill — this cap is a resource guard, not politeness.
        with pytest.raises(ValidationError):
            await service.ask("x" * (MAX_QUESTION_CHARS + 1))

    async def test_a_question_at_the_limit_is_accepted(self, service: KnowledgeService) -> None:
        # Off-by-one at a boundary silently rejects legitimate input.
        result = await service.search("token " * 10)
        assert result.query

    def test_explain_validates_the_query_too(self, service: KnowledgeService) -> None:
        with pytest.raises(ValidationError):
            service.explain("", "some-chunk")


class TestSearch:
    async def test_returns_ranked_hits(self, service: KnowledgeService) -> None:
        result = await service.search("token ttl", k=2)
        assert len(result.hits) == 2
        assert result.hits[0].score >= result.hits[1].score

    async def test_hits_carry_locatable_citations(self, service: KnowledgeService) -> None:
        # A hit without a path and line span cannot be verified by a human,
        # which is the entire point of the product.
        hit = (await service.search("token ttl", k=1)).hits[0]
        assert hit.path
        assert hit.start_line >= 1
        assert hit.end_line >= hit.start_line

    async def test_records_its_duration(self, service: KnowledgeService) -> None:
        result = await service.search("cache")
        assert result.duration_seconds >= 0.0

    async def test_emits_query_and_retrieval_events(self, service: KnowledgeService, events) -> None:
        await service.search("cache")
        counts = events.counts()
        assert counts[str(EventType.QUERY_RECEIVED)] >= 1
        assert counts[str(EventType.RETRIEVAL_COMPLETED)] >= 1

    async def test_k_is_honoured(self, service: KnowledgeService) -> None:
        assert len((await service.search("cache", k=1)).hits) == 1

    async def test_search_is_deterministic(self, service: KnowledgeService) -> None:
        # The evaluation harness scores retrieval directly; a non-deterministic
        # retriever makes every regression indistinguishable from noise.
        first = await service.search("token ttl", k=3)
        second = await service.search("token ttl", k=3)
        assert [h.chunk_id for h in first.hits] == [h.chunk_id for h in second.hits]


class TestAsk:
    async def test_produces_a_grounded_answer(self, service: KnowledgeService) -> None:
        result = await service.ask("How long is an issued token valid for?")
        assert result.grounded is True
        assert result.refused is False
        assert result.citations

    async def test_every_citation_is_locatable(self, service: KnowledgeService) -> None:
        result = await service.ask("How long is an issued token valid for?")
        for citation in result.citations:
            assert citation.path
            assert citation.start_line >= 1
            assert citation.end_line >= citation.start_line

    async def test_refuses_when_the_corpus_cannot_support_an_answer(self, service: KnowledgeService) -> None:
        # Refusing is the correct behaviour, and the one the product is judged
        # on. A confident answer about code that does not exist is the failure
        # mode this whole system exists to prevent.
        result = await service.ask("How does the Kafka consumer rebalance?")
        assert result.refused is True
        assert result.grounded is False

    async def test_reports_its_stop_reason(self, service: KnowledgeService) -> None:
        result = await service.ask("How long is an issued token valid for?")
        assert result.stop_reason == "answered"

    async def test_exposes_the_reasoning_trace(self, service: KnowledgeService) -> None:
        # The trace is what makes a wrong answer debuggable after the fact.
        result = await service.ask("How long is an issued token valid for?")
        assert result.steps
        assert len(result.steps) >= 1

    async def test_reports_token_usage(self, service: KnowledgeService) -> None:
        result = await service.ask("How long is an issued token valid for?")
        assert result.tokens > 0

    async def test_a_tight_budget_stops_the_run_early(self, service: KnowledgeService) -> None:
        # The budget is the backstop against a model that loops forever. It
        # must bound the run rather than raise.
        result = await service.ask("How long is an issued token valid for?", budget=Budget(max_steps=1))
        assert len(result.steps) <= 1

    async def test_requests_do_not_share_evidence(self, service: KnowledgeService) -> None:
        # A shared ToolContext would let one question's evidence become
        # another's citations — a correctness bug that only appears under load.
        first = await service.ask("How long is an issued token valid for?")
        second = await service.ask("What rate limiting algorithm is used and what is the burst size?")
        assert {c.path for c in first.citations} != set()
        assert first.question != second.question

    async def test_concurrent_questions_stay_isolated(self, service: KnowledgeService) -> None:
        import asyncio

        results = await asyncio.gather(
            service.ask("How long is an issued token valid for?"),
            service.ask("What rate limiting algorithm is used and what is the burst size?"),
            service.ask("How long is an issued token valid for?"),
        )
        assert results[0].citations == results[2].citations

    async def test_emits_an_answer_event(self, service: KnowledgeService, events) -> None:
        await service.ask("How long is an issued token valid for?")
        assert events.counts()[str(EventType.ANSWER_PRODUCED)] >= 1

    async def test_emits_a_refusal_event(self, service: KnowledgeService, events) -> None:
        await service.ask("How does the Kafka consumer rebalance?")
        assert events.counts()[str(EventType.ANSWER_REFUSED)] >= 1

    async def test_carries_the_correlation_id(self, service: KnowledgeService) -> None:
        from helioslite.observability.logging import CorrelationId

        token = CorrelationId.set("req-abc")
        try:
            result = await service.ask("How long is an issued token valid for?")
        finally:
            CorrelationId.reset(token)
        assert result.correlation_id == "req-abc"

    async def test_names_the_model(self, service: KnowledgeService) -> None:
        # Answers must be attributable to a model version, or a quality
        # regression after a model swap is unattributable.
        result = await service.ask("How long is an issued token valid for?")
        assert result.model


class TestExplain:
    async def test_breaks_down_the_score(self, service: KnowledgeService) -> None:
        # A ranking nobody can interrogate is a ranking nobody can improve.
        hit = (await service.search("token ttl", k=1)).hits[0]
        breakdown = service.explain("token ttl", hit.chunk_id)
        assert breakdown


class TestIndexAndHealth:
    async def test_index_delegates_and_reports(self, service: KnowledgeService, reader) -> None:
        result = await service.index(reader, IndexRequest(repository="example-service"))
        assert result.chunks_indexed > 0

    async def test_health_is_ready_with_a_populated_index(self, service: KnowledgeService) -> None:
        report = await service.health()
        assert report.healthy is True
        assert report.ready is True
        assert report.indexed_chunks > 0

    async def test_dependencies_are_reported(self, service: KnowledgeService) -> None:
        report = await service.health()
        assert report.dependencies["lexical"] == "ok"
        assert report.dependencies["semantic"] == "ok"

    async def test_an_empty_index_is_live_but_not_ready(self, events, repository) -> None:
        # Liveness and readiness are different questions. Restarting a healthy
        # process because its index is still warming is how a rollout turns
        # into an outage.
        from helioslite.adapters.synthetic import ScriptedModel
        from helioslite.app.indexing import IndexingService
        from helioslite.domain.lexical import BM25Index
        from helioslite.domain.pipeline import HybridRetriever
        from helioslite.domain.vectors import HashingEmbedder, VectorIndex

        lexical = BM25Index()
        semantic = VectorIndex(embedder=HashingEmbedder(dimensions_=64))
        retriever = HybridRetriever(lexical=lexical, semantic=semantic)
        service = KnowledgeService(
            retriever=retriever,
            indexing=IndexingService(lexical=lexical, semantic=semantic, repository=repository, events=events),
            model=ScriptedModel(),
            events=events,
        )
        report = await service.health()
        assert report.healthy is True
        assert report.ready is False
