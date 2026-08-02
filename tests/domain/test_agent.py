"""The bounded tool-calling loop."""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from helioslite.domain.agent import (
    Agent,
    AgentConfig,
    LanguageModel,
    Message,
    ModelResponse,
    StopReason,
)
from helioslite.domain.budget import Budget
from helioslite.domain.documents import Chunk, Language, Span
from helioslite.domain.errors import AgentLoopError, GroundingError, HeliosError, UpstreamError
from helioslite.domain.grounding import CitationVerifier, GroundingPolicy
from helioslite.domain.tools import Param, ParamType, ToolRegistry, ToolSpec, function_tool

AUTH = Chunk(
    id="auth-1",
    repository="r",
    revision="HEAD",
    path="src/auth.py",
    span=Span(1, 10),
    content="TOKEN_TTL_SECONDS = 3600\nCLOCK_SKEW_SECONDS = 30\n",
    language=Language.PYTHON,
)


@dataclass(slots=True)
class Context:
    """Minimal stand-in for the real tool context."""

    seen: dict[str, Chunk] = field(default_factory=dict)

    def resolve_chunks(self, ids) -> list[Chunk]:
        return [self.seen[i] for i in ids if i in self.seen]


@dataclass(slots=True)
class ScriptedLM:
    """A model that replays a fixed list of responses.

    Scripting the model is what makes the loop testable at all: every branch —
    refusal, repetition, budget exhaustion, upstream failure — is reachable
    deterministically, which no real model can offer.
    """

    responses: list[ModelResponse]
    calls: list[tuple[int, int]] = field(default_factory=list)
    name_: str = "scripted-test"

    @property
    def name(self) -> str:
        return self.name_

    async def decide(self, messages: list[Message], tools) -> ModelResponse:
        self.calls.append((len(messages), len(tools)))
        if not self.responses:
            return ModelResponse(answer="ran out of script")
        return self.responses.pop(0)


@dataclass(slots=True)
class ExplodingLM:
    error: Exception
    name_: str = "exploding"

    @property
    def name(self) -> str:
        return self.name_

    async def decide(self, messages, tools) -> ModelResponse:
        raise self.error


SEARCH = ToolSpec(
    name="search_code",
    description="Search the code.",
    params=(Param(name="query", type=ParamType.STRING, description="query"),),
)


def _registry(*, fail: bool = False) -> ToolRegistry:
    async def search(query: str, context: Context) -> tuple[str, tuple[str, ...]]:
        if fail:
            raise RuntimeError("search backend down")
        context.seen[AUTH.id] = AUTH
        return (f"src/auth.py:1-10\n{AUTH.content}", (AUTH.id,))

    registry = ToolRegistry()
    registry.register(function_tool(SEARCH, search))
    return registry


GOOD_ANSWER = "TOKEN_TTL_SECONDS is 3600 seconds and CLOCK_SKEW_SECONDS is 30 [src/auth.py:1-10]."


def _agent(model: LanguageModel, *, config: AgentConfig | None = None, registry: ToolRegistry | None = None) -> Agent:
    return Agent(model=model, registry=registry or _registry(), config=config)


class TestHappyPath:
    async def test_searches_then_answers(self) -> None:
        model = ScriptedLM(
            [
                ModelResponse(tool="search_code", arguments={"query": "token ttl"}, reasoning="look it up"),
                ModelResponse(answer=GOOD_ANSWER),
            ]
        )
        answer = await _agent(model).run("How long is a token valid?", Context())
        assert answer.refused is False
        assert answer.trace.stop_reason is StopReason.ANSWERED
        assert answer.grounding.grounded is True
        assert answer.citations

    async def test_evidence_is_collected_from_tool_results(self) -> None:
        model = ScriptedLM(
            [
                ModelResponse(tool="search_code", arguments={"query": "token"}),
                ModelResponse(answer=GOOD_ANSWER),
            ]
        )
        answer = await _agent(model).run("q", Context())
        assert AUTH.id in {c.id for c in answer.evidence}

    async def test_the_trace_records_every_step(self) -> None:
        # The trace is the audit log. If it does not record the tool call, the
        # answer cannot be reproduced or challenged after the fact.
        model = ScriptedLM(
            [
                ModelResponse(tool="search_code", arguments={"query": "token"}),
                ModelResponse(answer=GOOD_ANSWER),
            ]
        )
        answer = await _agent(model).run("q", Context())
        assert len(answer.trace.steps) == 2
        assert answer.trace.tool_calls[0].name == "search_code"
        assert answer.trace.model == "scripted-test"

    async def test_usage_is_accumulated(self) -> None:
        model = ScriptedLM(
            [
                ModelResponse(tool="search_code", arguments={"query": "t"}, prompt_tokens=100, completion_tokens=10),
                ModelResponse(answer=GOOD_ANSWER, prompt_tokens=200, completion_tokens=40, microcents=9),
            ]
        )
        answer = await _agent(model).run("q", Context())
        assert answer.trace.usage.prompt_tokens == 300
        assert answer.trace.usage.microcents == 9

    async def test_answer_serialises(self) -> None:
        model = ScriptedLM(
            [
                ModelResponse(tool="search_code", arguments={"query": "t"}),
                ModelResponse(answer=GOOD_ANSWER),
            ]
        )
        payload = (await _agent(model).run("q", Context())).as_dict()
        assert payload["refused"] is False
        assert payload["citations"]

    async def test_tools_are_offered_to_the_model(self) -> None:
        model = ScriptedLM(
            [ModelResponse(tool="search_code", arguments={"query": "t"}), ModelResponse(answer=GOOD_ANSWER)]
        )
        await _agent(model).run("q", Context())
        assert model.calls[0][1] == 1


class TestRefusalPaths:
    async def test_rejects_an_empty_question(self) -> None:
        with pytest.raises(AgentLoopError):
            await _agent(ScriptedLM([])).run("   ", Context())

    async def test_answering_without_evidence_is_nudged_then_refused(self) -> None:
        # The nudge exists because a model's first instinct is to answer from
        # memory. One correction is fair; a second is a refusal.
        model = ScriptedLM(
            [
                ModelResponse(answer="Tokens last an hour, I am sure of it."),
                ModelResponse(tool="search_code", arguments={"query": "t"}),
                ModelResponse(answer="Still answering from memory, no citation."),
            ]
        )
        answer = await _agent(model).run("q", Context())
        assert answer.refused is True

    async def test_ungrounded_answer_is_refused(self) -> None:
        model = ScriptedLM(
            [
                ModelResponse(tool="search_code", arguments={"query": "t"}),
                ModelResponse(answer="The service publishes orders onto a Kafka topic [src/auth.py:1-10]."),
            ]
        )
        answer = await _agent(model).run("q", Context())
        assert answer.refused is True
        assert answer.trace.stop_reason is StopReason.UNGROUNDED

    async def test_ungrounded_can_be_returned_when_configured(self) -> None:
        config = AgentConfig(return_ungrounded=True)
        model = ScriptedLM(
            [
                ModelResponse(tool="search_code", arguments={"query": "t"}),
                ModelResponse(answer="The service publishes orders onto a Kafka topic [src/auth.py:1-10]."),
            ]
        )
        answer = await _agent(model, config=config).run("q", Context())
        assert answer.refused is False
        assert answer.grounding.grounded is False

    async def test_a_refusal_still_carries_a_grounding_report(self) -> None:
        # Never `None`: every consumer would need a null check and one of them
        # would forget, turning a refusal into an AttributeError.
        answer = await _agent(ScriptedLM([ModelResponse()])).run("q", Context())
        assert answer.grounding is not None
        assert answer.grounding.grounded is False

    async def test_a_model_returning_neither_tool_nor_answer_stops(self) -> None:
        answer = await _agent(ScriptedLM([ModelResponse()])).run("q", Context())
        assert answer.trace.stop_reason is StopReason.MODEL_ERROR
        assert answer.refused is True

    async def test_run_or_raise_raises_on_refusal(self) -> None:
        with pytest.raises(GroundingError):
            await _agent(ScriptedLM([ModelResponse()])).run_or_raise("q", Context())

    async def test_run_or_raise_returns_a_good_answer(self) -> None:
        model = ScriptedLM(
            [ModelResponse(tool="search_code", arguments={"query": "t"}), ModelResponse(answer=GOOD_ANSWER)]
        )
        assert (await _agent(model).run_or_raise("q", Context())).refused is False

    async def test_require_evidence_can_be_disabled(self) -> None:
        config = AgentConfig(require_evidence=False, return_ungrounded=True)
        model = ScriptedLM([ModelResponse(answer="An answer with four words at least.")])
        answer = await _agent(model, config=config).run("q", Context())
        assert answer.trace.stop_reason is StopReason.ANSWERED


class TestBudgetAndLoops:
    async def test_step_budget_stops_the_loop(self) -> None:
        # Without this, a model that always calls a tool never terminates.
        config = AgentConfig(budget=Budget(max_steps=2))
        model = ScriptedLM([ModelResponse(tool="search_code", arguments={"query": f"q{i}"}) for i in range(10)])
        answer = await _agent(model, config=config).run("q", Context())
        assert answer.trace.stop_reason is StopReason.BUDGET_EXCEEDED
        assert len(answer.trace.steps) <= 2

    async def test_tool_call_budget_stops_the_loop(self) -> None:
        config = AgentConfig(budget=Budget(max_tool_calls=1))
        model = ScriptedLM([ModelResponse(tool="search_code", arguments={"query": f"q{i}"}) for i in range(10)])
        answer = await _agent(model, config=config).run("q", Context())
        assert answer.trace.stop_reason is StopReason.BUDGET_EXCEEDED

    async def test_a_per_call_budget_overrides_the_default(self) -> None:
        model = ScriptedLM([ModelResponse(tool="search_code", arguments={"query": f"q{i}"}) for i in range(10)])
        answer = await _agent(model).run("q", Context(), budget=Budget(max_steps=1))
        assert len(answer.trace.steps) <= 1

    async def test_a_repeated_call_is_corrected_then_stopped(self) -> None:
        # Identical repeated calls are the single most common agent failure.
        # The loop tells the model once, then gives up rather than burning the
        # entire budget on the same query.
        model = ScriptedLM([ModelResponse(tool="search_code", arguments={"query": "same"}) for _ in range(8)])
        answer = await _agent(model).run("q", Context())
        assert answer.trace.stop_reason is StopReason.LOOP_DETECTED

    async def test_repeat_tolerance_is_configurable(self) -> None:
        config = AgentConfig(repeat_tolerance=3, budget=Budget(max_steps=20))
        model = ScriptedLM([ModelResponse(tool="search_code", arguments={"query": "same"}) for _ in range(20)])
        answer = await _agent(model, config=config).run("q", Context())
        assert answer.trace.stop_reason is StopReason.LOOP_DETECTED
        assert len(answer.trace.steps) > 3

    async def test_evidence_is_capped(self) -> None:
        config = AgentConfig(max_evidence_chunks=1, budget=Budget(max_steps=6))
        model = ScriptedLM(
            [
                ModelResponse(tool="search_code", arguments={"query": "a"}),
                ModelResponse(tool="search_code", arguments={"query": "b"}),
                ModelResponse(answer=GOOD_ANSWER),
            ]
        )
        answer = await _agent(model, config=config).run("q", Context())
        assert len(answer.evidence) <= 1


class TestFailureHandling:
    async def test_a_failing_tool_becomes_an_observation(self) -> None:
        # The run continues: "that tool broke" is information the model can act
        # on, and the alternative is a 500 for a recoverable problem.
        model = ScriptedLM(
            [
                ModelResponse(tool="search_code", arguments={"query": "t"}),
                ModelResponse(answer="Answering without any evidence at all."),
            ]
        )
        answer = await _agent(model, registry=_registry(fail=True)).run("q", Context())
        assert answer.trace.steps[0].result is not None
        assert answer.trace.steps[0].result.ok is False

    async def test_an_unknown_tool_becomes_an_observation(self) -> None:
        model = ScriptedLM(
            [
                ModelResponse(tool="teleport", arguments={}),
                ModelResponse(tool="search_code", arguments={"query": "t"}),
                ModelResponse(answer=GOOD_ANSWER),
            ]
        )
        answer = await _agent(model).run("q", Context())
        assert answer.refused is False

    async def test_an_upstream_model_failure_propagates(self) -> None:
        # A dead model is not a refusal. Returning "I could not answer" would
        # hide an outage behind a plausible-looking product behaviour.
        with pytest.raises(UpstreamError):
            await _agent(ExplodingLM(UpstreamError("502 from provider", status=502))).run("q", Context())

    async def test_an_unexpected_model_failure_is_wrapped(self) -> None:
        with pytest.raises(HeliosError):
            await _agent(ExplodingLM(RuntimeError("client bug"))).run("q", Context())


class TestVerifierInjection:
    async def test_a_lenient_verifier_accepts_more(self) -> None:
        lenient = CitationVerifier(policy=GroundingPolicy(min_supported_ratio=0.0, min_citations=0))
        model = ScriptedLM(
            [
                ModelResponse(tool="search_code", arguments={"query": "t"}),
                ModelResponse(answer="Something entirely unrelated to the evidence here."),
            ]
        )
        agent = Agent(model=model, registry=_registry(), verifier=lenient)
        assert (await agent.run("q", Context())).refused is False

    async def test_a_strict_verifier_rejects_more(self) -> None:
        strict = CitationVerifier(policy=GroundingPolicy(min_citations=5))
        model = ScriptedLM(
            [
                ModelResponse(tool="search_code", arguments={"query": "t"}),
                ModelResponse(answer=GOOD_ANSWER),
            ]
        )
        agent = Agent(model=model, registry=_registry(), verifier=strict)
        assert (await agent.run("q", Context())).refused is True

    async def test_the_clock_is_injectable(self, clock) -> None:
        model = ScriptedLM(
            [ModelResponse(tool="search_code", arguments={"query": "t"}), ModelResponse(answer=GOOD_ANSWER)]
        )
        agent = Agent(model=model, registry=_registry(), clock=clock)
        assert (await agent.run("q", Context())).refused is False
