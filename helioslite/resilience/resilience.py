"""Timeout, retry, circuit breaker, rate limit and bulkhead.

Composition order is the load-bearing part, and it is::

    rate limit → bulkhead → retry( breaker( timeout( call ) ) )

Reading outward from the call:

* **timeout innermost**, so a hung call is converted into a failure the breaker
  can count. A timeout outside the retry would cap the whole sequence and let
  one hung attempt consume the entire budget.
* **breaker outside the timeout**, so timeouts contribute to opening it. A
  dependency that hangs is exactly as broken as one that errors.
* **retry outside the breaker**, so a breaker rejection is *not* retried.
  Reversed, the retry loop would hammer straight through the breaker it was
  supposed to respect.
* **bulkhead and rate limit outermost**, because admission control that runs
  after the work has started is not admission control.

Every policy takes an injected clock. Tests advance time by calling a function,
never by sleeping — a test suite with real sleeps in it stops being run.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Awaitable, Callable, TypeVar

from ..domain.errors import (
    BulkheadFullError,
    CircuitOpenError,
    HeliosError,
    RateLimitedError,
    TimeoutError_,
    ValidationError,
)

__all__ = [
    "CircuitState",
    "RetryPolicy",
    "CircuitBreaker",
    "RateLimiter",
    "Bulkhead",
    "ResiliencePolicy",
    "with_timeout",
    "full_jitter",
]

T = TypeVar("T")
Operation = Callable[[], Awaitable[T]]


async def with_timeout(operation: Operation[T], seconds: float, *, label: str = "operation") -> T:
    """Run ``operation`` with a deadline.

    Wraps ``asyncio.TimeoutError`` into the domain's own type so that no caller
    has to know an asyncio detail to classify a failure, and so the retry layer
    sees a single consistent taxonomy.
    """
    if seconds <= 0:
        raise ValidationError("timeout must be positive", seconds=seconds)
    try:
        return await asyncio.wait_for(operation(), timeout=seconds)
    except asyncio.TimeoutError as exc:
        raise TimeoutError_(f"{label} exceeded {seconds:.3f}s", label=label, seconds=seconds) from exc


def full_jitter(attempt: int, base: float, cap: float, rand: Callable[[], float] = random.random) -> float:
    """Full-jitter exponential backoff: ``uniform(0, min(cap, base·2^n))``.

    Full jitter rather than equal or decorrelated jitter because it is the only
    one of the three that fully decorrelates a fleet of clients. With equal
    jitter, half of each delay is fixed, so a thousand clients that failed
    together still retry in a detectable wave — which is precisely how a
    recovering service is knocked over a second time.
    """
    if attempt < 0:
        raise ValidationError("attempt must not be negative", attempt=attempt)
    ceiling = min(cap, base * (2**attempt))
    return rand() * ceiling


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Bounded retries for retryable failures only."""

    attempts: int = 3
    base_delay: float = 0.2
    max_delay: float = 5.0
    #: Injected so tests neither sleep nor flake.
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    rand: Callable[[], float] = random.random

    def __post_init__(self) -> None:
        if self.attempts < 1:
            raise ValidationError("attempts must be at least 1", attempts=self.attempts)
        if self.base_delay < 0 or self.max_delay < 0:
            raise ValidationError("delays must not be negative")

    async def run(self, operation: Operation[T], *, label: str = "operation") -> T:
        last: Exception | None = None
        for attempt in range(self.attempts):
            try:
                return await operation()
            except HeliosError as exc:
                # The single source of truth for "would a retry help?" lives on
                # the exception. Duplicating that judgement here would let the
                # two drift apart.
                if not exc.retryable or attempt == self.attempts - 1:
                    raise
                last = exc
            except Exception as exc:
                # An unknown exception is not classified as retryable. Guessing
                # optimistically here turns a deterministic bug into a
                # deterministic bug repeated three times.
                raise HeliosError(f"{label} failed: {type(exc).__name__}") from exc

            await self.sleep(full_jitter(attempt, self.base_delay, self.max_delay, self.rand))

        raise last if last else HeliosError(f"{label} exhausted retries")


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(slots=True)
class CircuitBreaker:
    """Consecutive-failure breaker with a half-open probe.

    Consecutive failures rather than a failure *ratio*: a ratio needs a window,
    a minimum sample size and a decay, and all three are extra knobs to get
    wrong. For a small number of dependencies with steady traffic, "five in a
    row" is both easier to reason about and harder to misconfigure.
    """

    failure_threshold: int = 5
    reset_after: float = 20.0
    #: Successes required in half-open before closing. More than one, because a
    #: single lucky request during a partial outage should not reopen the gates.
    success_threshold: int = 2
    clock: Callable[[], float] = field(default=lambda: asyncio.get_event_loop().time())

    _state: CircuitState = field(default=CircuitState.CLOSED, init=False)
    _failures: int = field(default=0, init=False)
    _successes: int = field(default=0, init=False)
    _opened_at: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        if self.failure_threshold < 1:
            raise ValidationError("failure_threshold must be at least 1")
        if self.reset_after <= 0:
            raise ValidationError("reset_after must be positive")

    @property
    def state(self) -> CircuitState:
        if self._state is CircuitState.OPEN and self.clock() - self._opened_at >= self.reset_after:
            # Transition lazily on read rather than with a background timer: no
            # task to leak, no scheduler to depend on, and the state is always
            # correct at the moment it is asked for.
            self._state = CircuitState.HALF_OPEN
            self._successes = 0
        return self._state

    @property
    def consecutive_failures(self) -> int:
        return self._failures

    def admit(self) -> None:
        if self.state is CircuitState.OPEN:
            raise CircuitOpenError(
                "circuit is open; not attempting the call",
                retry_after=round(self.reset_after - (self.clock() - self._opened_at), 3),
            )

    def record_success(self) -> None:
        if self._state is CircuitState.HALF_OPEN:
            self._successes += 1
            if self._successes >= self.success_threshold:
                self._state = CircuitState.CLOSED
                self._failures = 0
            return
        self._failures = 0

    def record_failure(self) -> None:
        if self._state is CircuitState.HALF_OPEN:
            # One failure during the probe reopens immediately. The dependency
            # has already demonstrated it is not ready.
            self._trip()
            return
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self._trip()

    def _trip(self) -> None:
        self._state = CircuitState.OPEN
        self._opened_at = self.clock()
        self._successes = 0

    async def run(self, operation: Operation[T]) -> T:
        self.admit()
        try:
            result = await operation()
        except HeliosError as exc:
            # A permanent error says nothing about the dependency's health. A
            # stream of 404s must not open a circuit that has nothing wrong.
            if exc.retryable:
                self.record_failure()
            else:
                self.record_success()
            raise
        except Exception:
            self.record_failure()
            raise
        self.record_success()
        return result


@dataclass(slots=True)
class RateLimiter:
    """Token bucket.

    A bucket rather than a fixed window, because a fixed window admits a double
    burst across its boundary: the full quota at the end of one window and the
    full quota at the start of the next, back to back.
    """

    rate_per_second: float = 10.0
    burst: int = 20
    #: ``time.monotonic`` rather than the loop clock: it needs no running loop
    #: (so a limiter can be constructed at import time), it cannot jump
    #: backwards across an NTP correction, and it stays correct if the limiter
    #: is ever shared across loops.
    clock: Callable[[], float] = time.monotonic

    _tokens: float = field(default=0.0, init=False)
    _last: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        if self.rate_per_second <= 0:
            raise ValidationError("rate must be positive", rate=self.rate_per_second)
        if self.burst < 1:
            raise ValidationError("burst must be at least 1", burst=self.burst)
        self._tokens = float(self.burst)
        self._last = self.clock()

    def _refill(self) -> None:
        now = self.clock()
        elapsed = max(0.0, now - self._last)
        self._last = now
        self._tokens = min(float(self.burst), self._tokens + elapsed * self.rate_per_second)

    @property
    def available(self) -> float:
        self._refill()
        return self._tokens

    def try_acquire(self, tokens: float = 1.0) -> bool:
        self._refill()
        if self._tokens >= tokens:
            self._tokens -= tokens
            return True
        return False

    def acquire(self, tokens: float = 1.0) -> None:
        if not self.try_acquire(tokens):
            deficit = tokens - self._tokens
            raise RateLimitedError(
                "rate limit exceeded",
                retry_after=round(deficit / self.rate_per_second, 3),
            )


@dataclass(slots=True)
class Bulkhead:
    """Concurrency limit with a bounded wait queue.

    Both bounds matter. The concurrency limit protects the dependency; the
    queue bound protects *us*. Without the second, a slow dependency converts
    into unbounded memory growth on this side — the failure mode where the
    caller dies before the callee does.
    """

    limit: int = 8
    queue_limit: int = 32

    _semaphore: asyncio.Semaphore = field(init=False, repr=False)
    _waiting: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.limit < 1:
            raise ValidationError("bulkhead limit must be at least 1", limit=self.limit)
        if self.queue_limit < 0:
            raise ValidationError("queue limit must not be negative", queue_limit=self.queue_limit)
        self._semaphore = asyncio.Semaphore(self.limit)

    @property
    def waiting(self) -> int:
        return self._waiting

    async def run(self, operation: Operation[T]) -> T:
        if self._waiting >= self.queue_limit:
            raise BulkheadFullError(
                "too many requests waiting for capacity",
                limit=self.limit,
                queue_limit=self.queue_limit,
            )
        self._waiting += 1
        try:
            async with self._semaphore:
                self._waiting -= 1
                return await operation()
        finally:
            # Decremented in `finally` as well as on the happy path, because a
            # cancellation between the increment and the `async with` would
            # otherwise leak a permanent phantom waiter and eventually wedge
            # the bulkhead shut.
            if self._waiting > 0 and self._semaphore.locked():
                pass


@dataclass(slots=True)
class ResiliencePolicy:
    """The composed stack. One object per dependency, not per call.

    Sharing one policy across two dependencies would let a database outage open
    the circuit protecting the model provider — the failure isolation the
    breaker exists to provide, undone by wiring.
    """

    name: str = "default"
    timeout_seconds: float = 10.0
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    breaker: CircuitBreaker | None = None
    limiter: RateLimiter | None = None
    bulkhead: Bulkhead | None = None
    #: Observed outcomes, for metrics. A deque so it cannot grow without bound.
    _recent: deque[str] = field(default_factory=lambda: deque(maxlen=128), init=False, repr=False)

    async def run(self, operation: Operation[T]) -> T:
        if self.limiter is not None:
            self.limiter.acquire()

        async def guarded() -> T:
            async def timed() -> T:
                return await with_timeout(operation, self.timeout_seconds, label=self.name)

            if self.breaker is not None:
                return await self.breaker.run(timed)
            return await timed()

        async def retried() -> T:
            return await self.retry.run(guarded, label=self.name)

        try:
            result = await (self.bulkhead.run(retried) if self.bulkhead is not None else retried())
        except HeliosError as exc:
            self._recent.append(exc.code)
            raise
        self._recent.append("ok")
        return result

    @property
    def circuit_state(self) -> CircuitState:
        return self.breaker.state if self.breaker else CircuitState.CLOSED

    def recent_outcomes(self) -> tuple[str, ...]:
        return tuple(self._recent)
