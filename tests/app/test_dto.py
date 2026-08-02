"""Projection of a domain answer onto the application-layer DTO.

Guards the boundary where the trace's rich objects are flattened for
transport: a field typed ``int`` that silently receives a tuple type-checks
fine in Python and only fails at the GraphQL serialiser, in production.
"""

from __future__ import annotations

from helioslite.app.dto import AnswerResult
from helioslite.domain.agent import AgentAnswer, AgentStep, AgentTrace, StopReason
from helioslite.domain.budget import Usage
from helioslite.domain.grounding import GroundingReport
from helioslite.domain.tools import ToolCall, ToolResult


def _step(index: int, tool: str | None) -> AgentStep:
    if tool is None:
        return AgentStep(index=index, thought="done", call=None, result=None, answer="an answer")
    call = ToolCall.of(tool, {"query": "token ttl"})
    return AgentStep(
        index=index,
        thought=f"call {tool}",
        call=call,
        result=ToolResult(call=call, ok=True, content="src/auth.py:1-10"),
    )


def _answer(*tools: str) -> AgentAnswer:
    steps = tuple(_step(i, tool) for i, tool in enumerate(tools)) + (_step(len(tools), None),)
    return AgentAnswer(
        question="how long is a token valid?",
        answer="an answer",
        citations=(),
        evidence=(),
        grounding=GroundingReport(claims=(), citations=(), grounded=True, supported_ratio=1.0),
        trace=AgentTrace(
            steps=steps,
            stop_reason=StopReason.ANSWERED,
            usage=Usage(prompt_tokens=100, completion_tokens=20),
            model="scripted-test",
        ),
    )


class TestAnswerResultFromAgent:
    def test_tool_calls_is_a_count_not_the_calls(self) -> None:
        # Regression: this field was assigned the trace's tuple of ToolCall
        # objects. Every unit test passed; the GraphQL layer then refused to
        # serialise a tuple as Int, which only the contract suite caught.
        result = AnswerResult.from_agent(_answer("search_code", "read_file"), duration=0.5)
        assert result.tool_calls == 2
        assert isinstance(result.tool_calls, int)

    def test_a_run_with_no_tools_reports_zero(self) -> None:
        assert AnswerResult.from_agent(_answer(), duration=0.1).tool_calls == 0

    def test_steps_include_the_answering_step(self) -> None:
        result = AnswerResult.from_agent(_answer("search_code"), duration=0.1)
        assert [s.tool for s in result.steps] == ["search_code", None]
        assert result.tokens == 120
        assert result.stop_reason == str(StopReason.ANSWERED)
