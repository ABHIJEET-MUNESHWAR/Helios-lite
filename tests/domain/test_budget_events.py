"""Error taxonomy, budgets and domain events."""

from __future__ import annotations

import pytest

from helioslite.domain.budget import Budget, BudgetLedger, Usage
from helioslite.domain.errors import (
    BudgetExceededError,
    BulkheadFullError,
    CircuitOpenError,
    HeliosError,
    RateLimitedError,
    RetrievalError,
    TimeoutError_,
    ToolTimeoutError,
    UpstreamError,
    ValidationError,
)
from helioslite.domain.events import DomainEvent, EventEnvelope, EventType, new_event_id


class TestErrorTaxonomy:
    def test_every_error_is_a_helios_error(self) -> None:
        # One base class is what lets the API layer map failures to status
        # codes exhaustively instead of guessing.
        for error in (ValidationError("x"), RetrievalError("x"), UpstreamError("x")):
            assert isinstance(error, HeliosError)

    def test_context_is_carried_and_serialisable(self) -> None:
        error = ValidationError("bad k", value=0, field="k")
        payload = error.as_dict()
        assert payload["code"] == error.code
        assert payload["context"]["field"] == "k"

    def test_codes_are_distinct(self) -> None:
        codes = {ValidationError.code, RetrievalError.code, UpstreamError.code, CircuitOpenError.code}
        assert len(codes) == 4

    @pytest.mark.parametrize(
        "error",
        [RetrievalError("x"), ToolTimeoutError("x"), TimeoutError_("x"), RateLimitedError("x"), BulkheadFullError("x")],
    )
    def test_transient_failures_are_retryable(self, error: HeliosError) -> None:
        assert error.retryable is True

    @pytest.mark.parametrize("error", [ValidationError("x"), BudgetExceededError("x")])
    def test_deterministic_failures_are_not_retryable(self, error: HeliosError) -> None:
        assert error.retryable is False

    def test_an_open_circuit_is_not_retryable(self) -> None:
        # Retrying into an open breaker is the exact behaviour the breaker
        # exists to prevent; marking it retryable would defeat the pattern.
        assert CircuitOpenError("open").retryable is False

    @pytest.mark.parametrize("status", [None, 408, 429, 500, 503])
    def test_upstream_retryable_statuses(self, status: int | None) -> None:
        assert UpstreamError("x", status=status).retryable is True

    @pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
    def test_upstream_client_errors_are_not_retryable(self, status: int) -> None:
        # Retrying a 401 just burns the rate limit to get the same 401.
        assert UpstreamError("x", status=status).retryable is False

    def test_message_is_preserved(self) -> None:
        assert str(ValidationError("something specific")) == "something specific"


class TestBudget:
    def test_defaults_are_valid(self) -> None:
        assert Budget().max_steps > 0

    @pytest.mark.parametrize(
        "field",
        ["max_steps", "max_tool_calls", "max_prompt_tokens", "max_completion_tokens", "max_microcents"],
    )
    def test_negative_limits_are_rejected(self, field: str) -> None:
        with pytest.raises(ValidationError):
            Budget(**{field: -1})

    def test_max_seconds_must_be_positive(self) -> None:
        with pytest.raises(ValidationError):
            Budget(max_seconds=0.0)

    def test_scaled_multiplies_every_dimension(self) -> None:
        scaled = Budget(max_steps=10, max_tool_calls=20).scaled(2.0)
        assert scaled.max_steps == 20
        assert scaled.max_tool_calls == 40

    def test_scale_factor_must_be_positive(self) -> None:
        with pytest.raises(ValidationError):
            Budget().scaled(0.0)


class TestUsage:
    def test_total_tokens(self) -> None:
        assert Usage(prompt_tokens=100, completion_tokens=25).total_tokens == 125

    def test_serialises(self) -> None:
        assert "prompt_tokens" in Usage().as_dict()


class TestBudgetLedger:
    def test_a_fresh_ledger_passes(self, clock) -> None:
        ledger = BudgetLedger(budget=Budget())
        ledger.start(clock())
        ledger.check(clock())

    def test_step_limit(self, clock) -> None:
        ledger = BudgetLedger(budget=Budget(max_steps=2))
        ledger.start(clock())
        ledger.record_step()
        ledger.record_step()
        with pytest.raises(BudgetExceededError) as excinfo:
            ledger.check(clock())
        assert excinfo.value.context["dimension"] == "steps"

    def test_tool_call_limit(self, clock) -> None:
        ledger = BudgetLedger(budget=Budget(max_tool_calls=1))
        ledger.start(clock())
        ledger.record_tool_call()
        with pytest.raises(BudgetExceededError) as excinfo:
            ledger.check(clock())
        assert excinfo.value.context["dimension"] == "tool_calls"

    def test_prompt_token_limit(self, clock) -> None:
        ledger = BudgetLedger(budget=Budget(max_prompt_tokens=10))
        ledger.start(clock())
        ledger.record_tokens(prompt=11, completion=0)
        with pytest.raises(BudgetExceededError) as excinfo:
            ledger.check(clock())
        assert excinfo.value.context["dimension"] == "prompt_tokens"

    def test_completion_token_limit(self, clock) -> None:
        ledger = BudgetLedger(budget=Budget(max_completion_tokens=5))
        ledger.start(clock())
        ledger.record_tokens(prompt=0, completion=6)
        with pytest.raises(BudgetExceededError):
            ledger.check(clock())

    def test_cost_limit(self, clock) -> None:
        # Cost is tracked separately from tokens because a model swap changes
        # the price per token without changing the token count at all.
        ledger = BudgetLedger(budget=Budget(max_microcents=100))
        ledger.start(clock())
        ledger.record_tokens(prompt=1, completion=1, microcents=101)
        with pytest.raises(BudgetExceededError) as excinfo:
            ledger.check(clock())
        assert excinfo.value.context["dimension"] == "microcents"

    def test_wall_clock_limit(self, clock) -> None:
        # Without a deadline, a slow upstream turns a 2-second question into a
        # request that holds a connection open for minutes.
        ledger = BudgetLedger(budget=Budget(max_seconds=5.0))
        ledger.start(clock())
        clock.advance(6.0)
        with pytest.raises(BudgetExceededError) as excinfo:
            ledger.check(clock())
        assert excinfo.value.context["dimension"] == "seconds"

    def test_elapsed_and_remaining(self, clock) -> None:
        ledger = BudgetLedger(budget=Budget(max_seconds=10.0, max_steps=3))
        ledger.start(clock())
        clock.advance(4.0)
        assert ledger.elapsed(clock()) == pytest.approx(4.0)
        assert ledger.remaining_seconds(clock()) == pytest.approx(6.0)
        ledger.record_step()
        assert ledger.remaining_steps() == 2

    def test_would_exceed_does_not_raise(self, clock) -> None:
        # The agent uses this to stop *cleanly* at the boundary rather than
        # taking an exception on a step it has already half-committed to.
        ledger = BudgetLedger(budget=Budget(max_steps=1))
        ledger.start(clock())
        assert ledger.would_exceed(clock()) is False
        ledger.record_step()
        assert ledger.would_exceed(clock()) is True

    def test_usage_snapshot_accumulates(self, clock) -> None:
        ledger = BudgetLedger(budget=Budget())
        ledger.start(clock())
        ledger.record_tokens(prompt=10, completion=5, microcents=7)
        ledger.record_tokens(prompt=1, completion=1, microcents=1)
        assert ledger.usage.prompt_tokens == 11
        assert ledger.usage.microcents == 8


class TestEvents:
    def test_event_ids_are_unique(self) -> None:
        first, second = new_event_id(), new_event_id()
        assert first != second

    def test_with_payload_does_not_mutate(self) -> None:
        original = DomainEvent(type=EventType.QUERY_RECEIVED, payload={"a": 1})
        extended = original.with_payload(b=2)
        assert original.payload == {"a": 1}
        assert extended.payload == {"a": 1, "b": 2}

    def test_envelope_exposes_the_type(self) -> None:
        envelope = EventEnvelope(event=DomainEvent(type=EventType.ANSWER_PRODUCED), id="e1")
        assert envelope.type is EventType.ANSWER_PRODUCED

    def test_envelope_serialises_for_the_wire(self) -> None:
        envelope = EventEnvelope(
            event=DomainEvent(type=EventType.ANSWER_REFUSED, payload={"reason": "ungrounded"}),
            id="e1",
            correlation_id="c1",
            occurred_at=1.5,
        )
        payload = envelope.as_dict()
        assert payload["type"] == EventType.ANSWER_REFUSED.value
        assert payload["correlation_id"] == "c1"
        assert payload["payload"]["reason"] == "ungrounded"

    def test_event_type_values_are_stable_strings(self) -> None:
        # Subscribers filter on these strings over the wire; renaming one is a
        # breaking API change, so the values are asserted explicitly.
        assert EventType.REPOSITORY_INDEXED.value == "repository.indexed"
        assert EventType.ANSWER_PRODUCED.value == "answer.produced"
