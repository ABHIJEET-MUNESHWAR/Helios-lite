"""Budgets: the thing that stops an agent loop from being unbounded.

An agent that decides its own next action can decide to keep going forever, and
the two ways it does so in practice are (a) a genuine loop — the same tool with
the same arguments, over and over — and (b) plausible-looking progress that
never converges. Both are bounded here, before any model is called.

Three independent ceilings, because they fail differently:

* **steps** — protects against loops. Cheap to check, catches (a) immediately.
* **tokens** — protects the bill. A run can take few steps and still be
  ruinous if each one stuffs 100 kB of context.
* **wall clock** — protects the caller. A run that is within step and token
  budget can still exceed a user's patience or an HTTP timeout.

The budget is a value object with an explicit clock, so tests advance time by
passing a number instead of sleeping.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from .errors import BudgetExceededError, ValidationError

__all__ = ["Budget", "BudgetLedger", "Usage"]


@dataclass(frozen=True, slots=True)
class Budget:
    """Ceilings for a single run."""

    max_steps: int = 8
    max_tool_calls: int = 16
    max_prompt_tokens: int = 24_000
    max_completion_tokens: int = 4_000
    max_seconds: float = 45.0
    #: Cost ceiling in integer micro-cents. Integer, because money in floats
    #: stops reconciling the moment you aggregate it.
    max_microcents: int = 500_000

    def __post_init__(self) -> None:
        for name, value in (
            ("max_steps", self.max_steps),
            ("max_tool_calls", self.max_tool_calls),
            ("max_prompt_tokens", self.max_prompt_tokens),
            ("max_completion_tokens", self.max_completion_tokens),
            ("max_microcents", self.max_microcents),
        ):
            if value < 0:
                raise ValidationError(f"{name} must not be negative", value=value)
        if self.max_seconds <= 0:
            raise ValidationError("max_seconds must be positive", value=self.max_seconds)

    def scaled(self, factor: float) -> Budget:
        """A proportionally larger or smaller budget.

        Used to give a complex, decomposed question more room than a lookup
        without needing a second constant for every field.
        """
        if factor <= 0:
            raise ValidationError("scale factor must be positive", factor=factor)
        return replace(
            self,
            max_steps=max(1, int(self.max_steps * factor)),
            max_tool_calls=max(1, int(self.max_tool_calls * factor)),
            max_prompt_tokens=int(self.max_prompt_tokens * factor),
            max_completion_tokens=int(self.max_completion_tokens * factor),
            max_seconds=self.max_seconds * factor,
            max_microcents=int(self.max_microcents * factor),
        )


@dataclass(frozen=True, slots=True)
class Usage:
    """What a run has consumed so far."""

    steps: int = 0
    tool_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    microcents: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def as_dict(self) -> dict[str, float | int]:
        return {
            "steps": self.steps,
            "tool_calls": self.tool_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "seconds": round(self.seconds, 3),
            "microcents": self.microcents,
        }


@dataclass(slots=True)
class BudgetLedger:
    """Tracks consumption against a :class:`Budget`.

    Deliberately mutable and deliberately *not* thread-safe: one ledger belongs
    to exactly one run. Sharing one across concurrent runs would be a bug that
    a lock would hide rather than fix.
    """

    budget: Budget = field(default_factory=Budget)
    started_at: float = 0.0
    usage: Usage = field(default_factory=Usage)

    def start(self, now: float) -> None:
        self.started_at = now

    def elapsed(self, now: float) -> float:
        return max(0.0, now - self.started_at)

    def remaining_steps(self) -> int:
        return max(0, self.budget.max_steps - self.usage.steps)

    def remaining_seconds(self, now: float) -> float:
        return max(0.0, self.budget.max_seconds - self.elapsed(now))

    def record_step(self) -> None:
        self.usage = replace(self.usage, steps=self.usage.steps + 1)

    def record_tool_call(self) -> None:
        self.usage = replace(self.usage, tool_calls=self.usage.tool_calls + 1)

    def record_tokens(self, prompt: int, completion: int, microcents: int = 0) -> None:
        self.usage = replace(
            self.usage,
            prompt_tokens=self.usage.prompt_tokens + max(0, prompt),
            completion_tokens=self.usage.completion_tokens + max(0, completion),
            microcents=self.usage.microcents + max(0, microcents),
        )

    def check(self, now: float) -> None:
        """Raise :class:`BudgetExceededError` if any ceiling has been passed.

        Called *before* each step rather than after, so the budget is enforced
        against work not yet done. Checking afterwards means the expensive call
        already happened and the ceiling was decorative.
        """
        self.usage = replace(self.usage, seconds=self.elapsed(now))
        b, u = self.budget, self.usage

        if u.steps >= b.max_steps:
            raise BudgetExceededError("step budget exhausted", limit=b.max_steps, dimension="steps")
        if u.tool_calls >= b.max_tool_calls:
            raise BudgetExceededError("tool call budget exhausted", limit=b.max_tool_calls, dimension="tool_calls")
        if u.prompt_tokens >= b.max_prompt_tokens:
            raise BudgetExceededError(
                "prompt token budget exhausted", limit=b.max_prompt_tokens, dimension="prompt_tokens"
            )
        if u.completion_tokens >= b.max_completion_tokens:
            raise BudgetExceededError(
                "completion token budget exhausted", limit=b.max_completion_tokens, dimension="completion_tokens"
            )
        if u.microcents >= b.max_microcents:
            raise BudgetExceededError("cost budget exhausted", limit=b.max_microcents, dimension="microcents")
        if u.seconds >= b.max_seconds:
            raise BudgetExceededError("time budget exhausted", limit=b.max_seconds, dimension="seconds")

    def would_exceed(self, now: float) -> bool:
        """Non-raising form, for deciding whether one more step is affordable."""
        try:
            self.check(now)
        except BudgetExceededError:
            return True
        return False
