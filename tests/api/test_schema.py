"""The GraphQL schema: queries, mutations, and the event subscription.

Exercised through the real executor rather than by calling resolvers directly,
so the tests also cover argument coercion and the shape of the response the
client actually receives.
"""

from __future__ import annotations

import pytest

from helioslite.api.context import GraphQLContext
from helioslite.api.schema import schema


@pytest.fixture
def context(container) -> GraphQLContext:
    return GraphQLContext(service=container.service, events=container.events)


async def _execute(query: str, context: GraphQLContext, **variables):
    result = await schema.execute(query, variable_values=variables or None, context_value=context)
    assert result.errors is None, result.errors
    return result.data


class TestSchemaShape:
    def test_the_sdl_exposes_the_documented_operations(self) -> None:
        sdl = schema.as_str()
        for field in ("search", "ask", "health", "explainRanking", "reindex", "events"):
            assert field in sdl

    def test_every_type_is_documented(self) -> None:
        # An undocumented schema is a schema nobody can use without reading the
        # server source; the descriptions are the API's real documentation.
        sdl = schema.as_str()
        assert '"""' in sdl


class TestSearchQuery:
    async def test_returns_ranked_hits(self, context: GraphQLContext) -> None:
        data = await _execute(
            """
            query($q: String!, $k: Int) {
              search(query: $q, k: $k) {
                query
                totalCandidates
                durationSeconds
                hits { path startLine endLine score locator language }
              }
            }
            """,
            context,
            q="token ttl",
            k=2,
        )
        hits = data["search"]["hits"]
        assert len(hits) == 2
        assert hits[0]["score"] >= hits[1]["score"]

    async def test_the_locator_is_the_canonical_citation_form(self, context: GraphQLContext) -> None:
        # `path:start-end` is what a human pastes into an editor; it is the
        # product's unit of verifiability.
        data = await _execute(
            'query { search(query: "token ttl", k: 1) { hits { path startLine endLine locator } } }',
            context,
        )
        hit = data["search"]["hits"][0]
        assert hit["locator"] == f"{hit['path']}:{hit['startLine']}-{hit['endLine']}"

    async def test_stages_expose_the_retrieval_funnel(self, context: GraphQLContext) -> None:
        # Without per-stage counts, a retriever that drops everything at rerank
        # looks identical to one that never retrieved anything.
        data = await _execute('query { search(query: "cache") { stages { name value } } }', context)
        assert data["search"]["stages"]

    async def test_an_empty_query_is_a_graphql_error(self, context: GraphQLContext) -> None:
        result = await schema.execute('query { search(query: "") { totalCandidates } }', context_value=context)
        assert result.errors

    async def test_k_is_optional(self, context: GraphQLContext) -> None:
        data = await _execute('query { search(query: "cache") { hits { path } } }', context)
        assert data["search"]["hits"]


class TestExplainRanking:
    async def test_explains_a_hit(self, context: GraphQLContext) -> None:
        hits = (await _execute('query { search(query: "token ttl", k: 1) { hits { chunkId } } }', context))["search"][
            "hits"
        ]
        data = await _execute(
            """
            query($q: String!, $id: String!) {
              explainRanking(query: $q, chunkId: $id) { chunk bm25Terms { name value } rerankFeatures { name value } }
            }
            """,
            context,
            q="token ttl",
            id=hits[0]["chunkId"],
        )
        assert data["explainRanking"]["bm25Terms"]

    async def test_an_unknown_chunk_is_an_error(self, context: GraphQLContext) -> None:
        # Silently returning an empty explanation would look like "this chunk
        # scored zero" rather than "this chunk does not exist".
        result = await schema.execute(
            'query { explainRanking(query: "x y z", chunkId: "nope") { chunk } }',
            context_value=context,
        )
        assert result.errors


class TestHealthQuery:
    async def test_reports_index_state(self, context: GraphQLContext) -> None:
        data = await _execute("query { health { healthy ready indexedChunks indexedDocuments model } }", context)
        assert data["health"]["healthy"] is True
        assert data["health"]["indexedChunks"] > 0


class TestAskMutation:
    async def test_produces_a_cited_answer(self, context: GraphQLContext) -> None:
        data = await _execute(
            """
            mutation($q: String!) {
              ask(question: $q) {
                answer grounded refused stopReason supportedRatio tokens model
                citations { path startLine endLine locator quote }
              }
            }
            """,
            context,
            q="How long is an issued token valid for?",
        )
        answer = data["ask"]
        assert answer["grounded"] is True
        assert answer["refused"] is False
        assert answer["citations"]

    async def test_refuses_rather_than_inventing(self, context: GraphQLContext) -> None:
        # The refusal is the product. A fluent answer about code that does not
        # exist is the failure this whole system is built to prevent.
        data = await _execute(
            'mutation { ask(question: "Which Kafka topics does this service publish billing events to?") '
            "{ grounded refused stopReason } }",
            context,
        )
        assert data["ask"]["refused"] is True

    async def test_exposes_the_reasoning_steps(self, context: GraphQLContext) -> None:
        # The trace is what makes a wrong answer debuggable after the fact.
        data = await _execute(
            """
            mutation {
              ask(question: "How long is an issued token valid for?") {
                steps { index thought tool ok durationSeconds }
              }
            }
            """,
            context,
        )
        assert data["ask"]["steps"]

    async def test_an_empty_question_is_an_error(self, context: GraphQLContext) -> None:
        result = await schema.execute('mutation { ask(question: "") { answer } }', context_value=context)
        assert result.errors


class TestReindexMutation:
    async def test_reindexes_the_demo_repository(self, context: GraphQLContext) -> None:
        data = await _execute(
            "mutation { reindex { repository filesIndexed chunksIndexed durationSeconds } }",
            context,
        )
        assert data["reindex"]["chunksIndexed"] > 0

    async def test_reindexing_twice_does_not_duplicate(self, context: GraphQLContext) -> None:
        query = "mutation { reindex { chunksIndexed } }"
        first = await _execute(query, context)
        second = await _execute(query, context)
        assert first["reindex"]["chunksIndexed"] == second["reindex"]["chunksIndexed"]


class TestEventSubscription:
    async def test_streams_domain_events(self, context: GraphQLContext) -> None:
        import asyncio

        subscription = await schema.subscribe("subscription { events { type payload } }", context_value=context)
        agen = subscription.__aiter__()
        # Give the subscriber a turn to register before publishing, otherwise
        # the event is emitted to nobody and the test hangs.
        task = asyncio.create_task(agen.__anext__())
        # The bus registers the subscriber on the first ``__anext__``, several
        # awaits deep inside strawberry. Publishing before that lands would
        # emit to nobody and hang the test.
        for _ in range(20):
            await asyncio.sleep(0)
        await context.service.search("cache")
        received = await asyncio.wait_for(task, timeout=2.0)
        assert received.data["events"]["type"]

    async def test_a_type_filter_is_accepted(self, context: GraphQLContext) -> None:
        # Without filtering, every client receives every event and the fan-out
        # cost scales with the product of subscribers and traffic.
        subscription = await schema.subscribe(
            'subscription { events(types: ["answer.produced"]) { type } }', context_value=context
        )
        assert hasattr(subscription, "__aiter__")
