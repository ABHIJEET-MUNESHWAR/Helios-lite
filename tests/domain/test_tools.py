"""Tool schemas, validation and dispatch."""

from __future__ import annotations

import asyncio

import pytest

from helioslite.domain.errors import ToolNotFoundError, ValidationError
from helioslite.domain.tools import (
    MAX_RESULT_CHARS,
    Param,
    ParamType,
    ToolCall,
    ToolRegistry,
    ToolResult,
    ToolSpec,
    function_tool,
)

SPEC = ToolSpec(
    name="echo",
    description="Echo the input back.",
    params=(
        Param(name="text", type=ParamType.STRING, description="what to echo"),
        Param(name="times", type=ParamType.INTEGER, description="repeats", required=False, default=1, minimum=1),
    ),
)


class TestParamCoercion:
    def test_accepts_the_declared_type(self) -> None:
        assert Param(name="n", type=ParamType.INTEGER, description="d").coerce(5) == 5

    def test_coerces_a_numeric_string(self) -> None:
        # Models routinely emit `"k": "5"`. Rejecting that wastes a whole turn
        # on a mistake that is unambiguous to fix.
        assert Param(name="n", type=ParamType.INTEGER, description="d").coerce("5") == 5

    def test_rejects_a_non_numeric_string(self) -> None:
        with pytest.raises(ValidationError):
            Param(name="n", type=ParamType.INTEGER, description="d").coerce("five")

    def test_rejects_a_bool_as_an_integer(self) -> None:
        # Python says `True == 1`. A tool taking `limit=True` would silently
        # fetch one result instead of erroring.
        with pytest.raises(ValidationError):
            Param(name="n", type=ParamType.INTEGER, description="d").coerce(True)

    def test_coerces_numbers(self) -> None:
        assert Param(name="x", type=ParamType.NUMBER, description="d").coerce("1.5") == 1.5

    @pytest.mark.parametrize(("value", "expected"), [("true", True), ("false", False), (True, True)])
    def test_coerces_booleans(self, value, expected) -> None:
        assert Param(name="b", type=ParamType.BOOLEAN, description="d").coerce(value) is expected

    def test_rejects_a_nonsense_boolean(self) -> None:
        with pytest.raises(ValidationError):
            Param(name="b", type=ParamType.BOOLEAN, description="d").coerce("maybe")

    def test_coerces_arrays(self) -> None:
        assert Param(name="a", type=ParamType.ARRAY, description="d").coerce(["x"]) == ["x"]

    def test_splits_a_comma_separated_array(self) -> None:
        # Models emit `"tags": "a, b"` about as often as a real list. Splitting
        # is unambiguous and saves a wasted turn.
        assert Param(name="a", type=ParamType.ARRAY, description="d").coerce("x, y") == ["x", "y"]

    def test_rejects_a_non_array(self) -> None:
        with pytest.raises(ValidationError):
            Param(name="a", type=ParamType.ARRAY, description="d").coerce(42)

    def test_enforces_an_enum(self) -> None:
        param = Param(name="mode", type=ParamType.STRING, description="d", enum=("fast", "slow"))
        assert param.coerce("fast") == "fast"
        with pytest.raises(ValidationError):
            param.coerce("sideways")

    def test_enforces_bounds(self) -> None:
        param = Param(name="k", type=ParamType.INTEGER, description="d", minimum=1, maximum=10)
        assert param.coerce(5) == 5
        with pytest.raises(ValidationError):
            param.coerce(0)
        with pytest.raises(ValidationError):
            param.coerce(11)

    def test_schema_shape(self) -> None:
        schema = Param(name="k", type=ParamType.INTEGER, description="how many", minimum=1).as_schema()
        assert schema["type"] == "integer"
        assert schema["description"] == "how many"


class TestToolSpec:
    def test_rejects_an_invalid_name(self) -> None:
        # Names travel into the model's function-calling schema, where most
        # providers enforce this character set anyway.
        with pytest.raises(ValidationError):
            ToolSpec(name="not a name!", description="d")

    def test_rejects_duplicate_parameters(self) -> None:
        with pytest.raises(ValidationError):
            ToolSpec(
                name="t",
                description="d",
                params=(
                    Param(name="x", type=ParamType.STRING, description="d"),
                    Param(name="x", type=ParamType.STRING, description="d"),
                ),
            )

    def test_schema_is_a_json_schema_declaration(self) -> None:
        schema = SPEC.as_schema()
        assert schema["name"] == "echo"
        assert "text" in schema["parameters"]["properties"]
        assert schema["parameters"]["required"] == ["text"]
        # Optional parameters must not be listed as required, or every call
        # the model makes without them is rejected before it runs.
        assert "times" not in schema["parameters"]["required"]

    def test_validate_fills_defaults(self) -> None:
        assert SPEC.validate({"text": "hi"})["times"] == 1

    def test_validate_rejects_a_missing_required_parameter(self) -> None:
        with pytest.raises(ValidationError):
            SPEC.validate({})

    def test_validate_rejects_an_unknown_parameter(self) -> None:
        # A model inventing a parameter is a signal it misread the schema.
        # Silently dropping it produces a subtly wrong tool call instead.
        with pytest.raises(ValidationError):
            SPEC.validate({"text": "hi", "colour": "red"})


class TestToolResult:
    def test_render_marks_success(self) -> None:
        result = ToolResult.success(ToolCall.of("echo", {"text": "hi"}), "content")
        assert 'status="ok"' in result.render() or "ok" in result.render()

    def test_render_marks_failure(self) -> None:
        result = ToolResult.failure(ToolCall.of("echo", {}), "boom")
        assert result.ok is False
        assert "boom" in result.render()

    def test_oversized_content_is_truncated(self) -> None:
        # An untruncated grep over a large repo would blow the prompt budget in
        # one call and end the run before it started.
        result = ToolResult.success(ToolCall.of("echo", {}), "x" * (MAX_RESULT_CHARS * 2))
        assert result.truncated is True
        assert len(result.content) <= MAX_RESULT_CHARS + 200

    def test_chunk_ids_are_carried(self) -> None:
        result = ToolResult.success(ToolCall.of("echo", {}), "c", chunk_ids=("a", "b"))
        assert result.chunk_ids == ("a", "b")


class TestToolCall:
    def test_signature_is_stable_across_key_order(self) -> None:
        # Loop detection compares signatures. If key order mattered, the same
        # repeated call would look novel every time.
        first = ToolCall.of("t", {"a": 1, "b": 2}).signature()
        second = ToolCall.of("t", {"b": 2, "a": 1}).signature()
        assert first == second

    def test_signature_distinguishes_arguments(self) -> None:
        assert ToolCall.of("t", {"a": 1}).signature() != ToolCall.of("t", {"a": 2}).signature()

    def test_arguments_round_trip(self) -> None:
        assert ToolCall.of("t", {"a": 1, "b": "x"}).as_dict() == {"a": 1, "b": "x"}


async def _echo(text: str, times: int = 1) -> str:
    return text * times


class TestToolRegistry:
    def test_register_and_lookup(self) -> None:
        registry = ToolRegistry()
        registry.register(function_tool(SPEC, _echo))
        assert registry.has("echo")
        assert registry.names() == ("echo",)

    def test_duplicate_registration_is_rejected(self) -> None:
        registry = ToolRegistry()
        registry.register(function_tool(SPEC, _echo))
        with pytest.raises(ValidationError):
            registry.register(function_tool(SPEC, _echo))

    def test_unknown_tool_reports_the_alternatives(self) -> None:
        # The message goes back to the model as an observation, so listing the
        # real names is what lets it recover on the next turn.
        registry = ToolRegistry()
        registry.register(function_tool(SPEC, _echo))
        with pytest.raises(ToolNotFoundError) as excinfo:
            registry.get("eco")
        assert "echo" in str(excinfo.value.context)

    def test_register_all_takes_a_sequence(self) -> None:
        registry = ToolRegistry()
        other = ToolSpec(name="other", description="d")
        registry.register_all((function_tool(SPEC, _echo), function_tool(other, lambda: "x")))
        assert set(registry.names()) == {"echo", "other"}

    def test_describe_mentions_every_tool(self) -> None:
        registry = ToolRegistry()
        registry.register(function_tool(SPEC, _echo))
        assert "echo" in registry.describe()

    def test_schemas_match_the_specs(self) -> None:
        registry = ToolRegistry()
        registry.register(function_tool(SPEC, _echo))
        assert registry.schemas()[0]["name"] == "echo"

    async def test_invoke_runs_the_handler(self) -> None:
        registry = ToolRegistry()
        registry.register(function_tool(SPEC, _echo))
        result = await registry.invoke("echo", {"text": "ab", "times": 2}, context=None)
        assert result.ok is True
        assert "abab" in result.content

    async def test_invoke_returns_a_failure_for_an_unknown_tool(self) -> None:
        # A failed tool call must come back as an *observation*, not an
        # exception: the model can recover from the former, not the latter.
        registry = ToolRegistry()
        result = await registry.invoke("nope", {}, context=None)
        assert result.ok is False
        assert result.error

    async def test_invoke_returns_a_failure_for_bad_arguments(self) -> None:
        registry = ToolRegistry()
        registry.register(function_tool(SPEC, _echo))
        result = await registry.invoke("echo", {}, context=None)
        assert result.ok is False

    async def test_invoke_surfaces_an_unexpected_handler_error(self) -> None:
        # A bare `except Exception` that hid the message once cost an hour of
        # debugging a `TypeError` that looked like a model failure.
        async def explode(text: str, times: int = 1) -> str:
            raise RuntimeError("handler exploded")

        registry = ToolRegistry()
        registry.register(function_tool(SPEC, explode))
        result = await registry.invoke("echo", {"text": "x"}, context=None)
        assert result.ok is False
        assert "handler exploded" in (result.error or "")

    async def test_invoke_enforces_the_spec_timeout(self) -> None:
        slow_spec = ToolSpec(name="slow", description="d", timeout_seconds=0.01)

        async def slow() -> str:
            await asyncio.sleep(5)
            return "never"

        registry = ToolRegistry()
        registry.register(function_tool(slow_spec, slow))
        result = await registry.invoke("slow", {}, context=None)
        assert result.ok is False
        assert "deadline" in (result.error or "")

    async def test_handler_receives_the_context_when_it_asks_for_it(self) -> None:
        # Injection is by parameter name, so a handler that does not need the
        # context is not forced to accept and ignore one.
        spec = ToolSpec(name="ctx", description="d")

        async def uses_context(context: object) -> str:
            return f"got {context}"

        registry = ToolRegistry()
        registry.register(function_tool(spec, uses_context))
        result = await registry.invoke("ctx", {}, context="sentinel")
        assert "sentinel" in result.content

    async def test_a_sync_handler_is_supported(self) -> None:
        spec = ToolSpec(name="sync", description="d")
        registry = ToolRegistry()
        registry.register(function_tool(spec, lambda: "plain"))
        result = await registry.invoke("sync", {}, context=None)
        assert "plain" in result.content

    async def test_duration_is_recorded(self) -> None:
        registry = ToolRegistry()
        registry.register(function_tool(SPEC, _echo))
        result = await registry.invoke("echo", {"text": "x"}, context=None)
        assert result.duration_seconds >= 0.0
