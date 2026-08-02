"""The HTTP language-model adapter.

The network is stubbed with ``httpx.MockTransport``: the interesting failure
modes here are malformed payloads, upstream errors and cost arithmetic, and
none of them need a real socket to reproduce.
"""

from __future__ import annotations

import json

import httpx
import pytest

from helioslite.adapters.llm.model import HttpLanguageModel, parse_response
from helioslite.domain.agent import Message, Role
from helioslite.domain.errors import UpstreamError, ValidationError
from helioslite.resilience.resilience import ResiliencePolicy, RetryPolicy


def _body(*, content: str | None = None, tool: str | None = None, arguments: str = "{}", usage=True):
    message: dict = {}
    if tool is not None:
        message["tool_calls"] = [{"function": {"name": tool, "arguments": arguments}}]
        message["content"] = "thinking"
    else:
        message["content"] = content
    body: dict = {"choices": [{"message": message}]}
    if usage:
        body["usage"] = {"prompt_tokens": 1000, "completion_tokens": 500}
    return body


def _model(handler, **kwargs) -> HttpLanguageModel:
    return HttpLanguageModel(
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        policy=ResiliencePolicy(name="test", retry=RetryPolicy(attempts=1)),
        **kwargs,
    )


class TestConstruction:
    def test_a_missing_base_url_is_rejected_at_construction(self) -> None:
        # Failing at startup beats failing on the first user request, when the
        # misconfiguration is far more expensive to discover.
        with pytest.raises(ValidationError):
            HttpLanguageModel(base_url="", api_key="k")

    def test_the_name_is_the_model_name(self) -> None:
        # Answers are attributed to this string; it must be the model, not the
        # adapter.
        model = HttpLanguageModel(base_url="http://x", api_key="k", model_name="gpt-4o-mini")
        assert model.name == "gpt-4o-mini"


class TestRequestShape:
    async def test_sends_the_bearer_token_and_model(self) -> None:
        captured: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["auth"] = request.headers.get("Authorization")
            captured["payload"] = json.loads(request.content)
            captured["url"] = str(request.url)
            return httpx.Response(200, json=_body(content="done"))

        await _model(handler).decide([Message(role=Role.USER, content="hi")], [])
        assert captured["auth"] == "Bearer sk-test"
        assert captured["payload"]["model"] == "gpt-4o-mini"
        assert captured["url"].endswith("/chat/completions")

    async def test_temperature_defaults_to_zero(self) -> None:
        # This is a retrieval task, not a creative one: a reproducible answer
        # is worth more than a varied one, and makes the eval suite meaningful.
        captured: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["payload"] = json.loads(request.content)
            return httpx.Response(200, json=_body(content="done"))

        await _model(handler).decide([Message(role=Role.USER, content="hi")], [])
        assert captured["payload"]["temperature"] == 0.0

    async def test_tools_are_wrapped_in_the_function_envelope(self) -> None:
        captured: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["payload"] = json.loads(request.content)
            return httpx.Response(200, json=_body(content="done"))

        schema = {"name": "search_code", "description": "d", "parameters": {"type": "object", "properties": {}}}
        await _model(handler).decide([Message(role=Role.USER, content="hi")], [schema])
        assert captured["payload"]["tools"][0]["type"] == "function"
        assert captured["payload"]["tool_choice"] == "auto"

    async def test_no_tool_keys_are_sent_when_there_are_no_tools(self) -> None:
        # Sending an empty tools array makes some providers reject the request
        # outright.
        captured: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["payload"] = json.loads(request.content)
            return httpx.Response(200, json=_body(content="done"))

        await _model(handler).decide([Message(role=Role.USER, content="hi")], [])
        assert "tools" not in captured["payload"]

    async def test_a_trailing_slash_on_the_base_url_is_tolerated(self) -> None:
        captured: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            return httpx.Response(200, json=_body(content="done"))

        model = HttpLanguageModel(
            base_url="https://api.example.com/v1/",
            api_key="k",
            client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
            policy=ResiliencePolicy(name="t", retry=RetryPolicy(attempts=1)),
        )
        await model.decide([Message(role=Role.USER, content="hi")], [])
        assert "//chat" not in captured["url"].removeprefix("https://")


class TestUpstreamFailures:
    @pytest.mark.parametrize("status", [400, 401, 429, 500, 503])
    async def test_error_statuses_become_upstream_errors(self, status: int) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(status, text="upstream said no")

        with pytest.raises(UpstreamError) as excinfo:
            await _model(handler).decide([Message(role=Role.USER, content="hi")], [])
        assert excinfo.value.context["status"] == status

    async def test_error_bodies_are_truncated(self) -> None:
        # An upstream error body can be a full HTML page; unbounded, it floods
        # the logs and can push out the lines that explain the failure.
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, text="x" * 10_000)

        with pytest.raises(UpstreamError) as excinfo:
            await _model(handler).decide([Message(role=Role.USER, content="hi")], [])
        assert len(excinfo.value.context["body"]) <= 500

    async def test_a_transport_failure_is_retryable_with_no_status(self) -> None:
        # No status means the request never landed, so the server cannot have
        # acted on it — which is what makes it safe to retry.
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused")

        with pytest.raises(UpstreamError) as excinfo:
            await _model(handler).decide([Message(role=Role.USER, content="hi")], [])
        assert excinfo.value.status is None
        assert excinfo.value.retryable is True

    @pytest.mark.parametrize(
        ("status", "retryable"),
        [(400, False), (401, False), (404, False), (408, True), (429, True), (500, True), (503, True)],
    )
    async def test_only_transient_statuses_are_retryable(self, status: int, retryable: bool) -> None:
        # Retrying a 401 burns the budget and never succeeds; not retrying a
        # 503 turns a blip into a user-visible failure.
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(status, text="no")

        with pytest.raises(UpstreamError) as excinfo:
            await _model(handler).decide([Message(role=Role.USER, content="hi")], [])
        assert excinfo.value.retryable is retryable

    async def test_malformed_json_is_an_upstream_error(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text="not json at all")

        with pytest.raises(UpstreamError):
            await _model(handler).decide([Message(role=Role.USER, content="hi")], [])


class TestParseResponse:
    def test_parses_a_plain_answer(self) -> None:
        response = parse_response(_body(content="the answer"))
        assert response.answer == "the answer"
        assert response.tool is None

    def test_parses_a_tool_call(self) -> None:
        response = parse_response(_body(tool="search_code", arguments='{"query": "ttl"}'))
        assert response.tool == "search_code"
        assert response.arguments == {"query": "ttl"}

    def test_invalid_tool_arguments_degrade_to_an_empty_dict(self) -> None:
        # Models do emit invalid JSON. An empty argument set lets the tool's own
        # validation produce a message the model can act on, which recovers far
        # more often than aborting the run.
        response = parse_response(_body(tool="search_code", arguments="{not json"))
        assert response.tool == "search_code"
        assert response.arguments == {}

    def test_non_object_tool_arguments_degrade_to_an_empty_dict(self) -> None:
        response = parse_response(_body(tool="search_code", arguments="[1, 2, 3]"))
        assert response.arguments == {}

    def test_an_empty_choice_list_is_an_error(self) -> None:
        with pytest.raises(UpstreamError):
            parse_response({"choices": []})

    def test_neither_tool_nor_content_is_an_error(self) -> None:
        # Silently returning an empty answer would let a broken upstream look
        # like a model that simply had nothing to say.
        with pytest.raises(UpstreamError):
            parse_response(_body(content=""))

    def test_missing_usage_is_tolerated(self) -> None:
        # Not every provider returns usage; losing cost data must not lose the
        # answer.
        response = parse_response(_body(content="hi", usage=False))
        assert response.prompt_tokens == 0

    def test_cost_is_computed_in_integer_microcents(self) -> None:
        # Floating-point money stops reconciling the moment it is summed.
        response = parse_response(_body(content="hi"), prompt_rate=15_000, completion_rate=60_000)
        assert response.microcents == (1000 * 15_000 + 500 * 60_000) // 1_000_000
        assert isinstance(response.microcents, int)

    def test_zero_rates_produce_zero_cost(self) -> None:
        assert parse_response(_body(content="hi")).microcents == 0

    def test_token_counts_are_carried_through(self) -> None:
        response = parse_response(_body(content="hi"))
        assert response.prompt_tokens == 1000
        assert response.completion_tokens == 500
