"""Timeouts, retries, circuit breaking, rate limiting and bulkheads."""

from __future__ import annotations

import asyncio

import pytest

from helioslite.domain.errors import (
    BulkheadFullError,
    CircuitOpenError,
    RateLimitedError,
    RetrievalError,
    TimeoutError_,
    ValidationError,
)
from helioslite.resilience import (
    Bulkhead,
    CircuitBreaker,
    CircuitState,
    RateLimiter,
    ResiliencePolicy,
    RetryPolicy,
    with_timeout,
)
from helioslite.resilience.resilience import full_jitter


class TestWithTimeout:
    async def test_returns_a_fast_result(self) -> None:
        async def fast() -> str:
            return "done"

        assert await with_timeout(fast, 1.0, label="fast") == "done"

    async def test_raises_on_a_slow_operation(self) -> None:
        async def slow() -> str:
            await asyncio.sleep(5)
            return "never"

        with pytest.raises(TimeoutError_):
            await with_timeout(slow, 0.01, label="slow")

    async def test_the_label_reaches_the_error_context(self) -> None:
        # Without the label, a timeout in a three-dependency call graph tells
        # you only that *something* was slow.
        async def slow() -> None:
            await asyncio.sleep(5)

        with pytest.raises(TimeoutError_) as excinfo:
            await with_timeout(slow, 0.01, label="embedding-service")
        assert excinfo.value.context.get("label") == "embedding-service"

    async def test_the_original_error_is_not_swallowed(self) -> None:
        async def broken() -> None:
            raise RetrievalError("index unavailable")

        with pytest.raises(RetrievalError):
            await with_timeout(broken, 1.0, label="broken")


class TestFullJitter:
    def test_is_bounded_by_the_exponential_ceiling(self) -> None:
        for attempt in range(6):
            assert 0.0 <= full_jitter(attempt, base=0.2, cap=5.0, rand=lambda: 1.0) <= 5.0

    def test_grows_with_the_attempt(self) -> None:
        one = full_jitter(1, base=0.2, cap=100.0, rand=lambda: 1.0)
        three = full_jitter(3, base=0.2, cap=100.0, rand=lambda: 1.0)
        assert three > one

    def test_respects_the_cap(self) -> None:
        # Uncapped exponential backoff reaches "retry in four hours" faster
        # than anyone expects.
        assert full_jitter(20, base=1.0, cap=10.0, rand=lambda: 1.0) <= 10.0

    def test_is_randomised(self) -> None:
        # Without jitter, every client that failed together retries together
        # and the thundering herd re-kills the dependency that just recovered.
        low = full_jitter(3, base=1.0, cap=100.0, rand=lambda: 0.0)
        high = full_jitter(3, base=1.0, cap=100.0, rand=lambda: 1.0)
        assert low < high


class TestRetryPolicy:
    async def test_returns_the_first_success(self, instant_sleep) -> None:
        calls = 0

        async def once() -> str:
            nonlocal calls
            calls += 1
            return "ok"

        assert await RetryPolicy(sleep=instant_sleep).run(once) == "ok"
        assert calls == 1

    async def test_retries_a_transient_failure(self, instant_sleep) -> None:
        calls = 0

        async def flaky() -> str:
            nonlocal calls
            calls += 1
            if calls < 3:
                raise RetrievalError("temporarily unavailable")
            return "ok"

        assert await RetryPolicy(attempts=3, sleep=instant_sleep).run(flaky) == "ok"
        assert calls == 3

    async def test_does_not_retry_a_deterministic_failure(self, instant_sleep) -> None:
        # Retrying a ValidationError just produces the same ValidationError
        # three times, more slowly, while holding a connection open.
        calls = 0

        async def invalid() -> None:
            nonlocal calls
            calls += 1
            raise ValidationError("k must be positive")

        with pytest.raises(ValidationError):
            await RetryPolicy(attempts=5, sleep=instant_sleep).run(invalid)
        assert calls == 1

    async def test_gives_up_after_the_attempt_budget(self, instant_sleep) -> None:
        calls = 0

        async def always_fails() -> None:
            nonlocal calls
            calls += 1
            raise RetrievalError("still down")

        with pytest.raises(RetrievalError):
            await RetryPolicy(attempts=3, sleep=instant_sleep).run(always_fails)
        assert calls == 3

    async def test_sleeps_between_attempts(self) -> None:
        delays: list[float] = []

        async def record(seconds: float) -> None:
            delays.append(seconds)

        async def always_fails() -> None:
            raise RetrievalError("down")

        with pytest.raises(RetrievalError):
            await RetryPolicy(attempts=3, sleep=record, rand=lambda: 1.0).run(always_fails)
        # One sleep fewer than attempts: no point sleeping after the last try.
        assert len(delays) == 2
        assert delays[1] >= delays[0]

    async def test_does_not_sleep_after_the_final_attempt(self, instant_sleep) -> None:
        slept: list[float] = []

        async def record(seconds: float) -> None:
            slept.append(seconds)

        async def always_fails() -> None:
            raise RetrievalError("down")

        with pytest.raises(RetrievalError):
            await RetryPolicy(attempts=1, sleep=record).run(always_fails)
        assert slept == []

    def test_attempts_must_be_positive(self) -> None:
        with pytest.raises(ValidationError):
            RetryPolicy(attempts=0)

    def test_delays_must_be_sane(self) -> None:
        with pytest.raises(ValidationError):
            RetryPolicy(base_delay=-1.0)


class TestCircuitBreaker:
    def test_starts_closed(self, clock) -> None:
        assert CircuitBreaker(clock=clock).state is CircuitState.CLOSED

    def test_opens_after_consecutive_failures(self, clock) -> None:
        breaker = CircuitBreaker(failure_threshold=3, clock=clock)
        for _ in range(3):
            breaker.record_failure()
        assert breaker.state is CircuitState.OPEN

    def test_a_success_resets_the_failure_run(self, clock) -> None:
        # *Consecutive* failures, not cumulative: a dependency that fails 1% of
        # the time forever should never trip the breaker.
        breaker = CircuitBreaker(failure_threshold=3, clock=clock)
        breaker.record_failure()
        breaker.record_failure()
        breaker.record_success()
        breaker.record_failure()
        assert breaker.state is CircuitState.CLOSED

    def test_an_open_breaker_rejects_immediately(self, clock) -> None:
        breaker = CircuitBreaker(failure_threshold=1, clock=clock)
        breaker.record_failure()
        with pytest.raises(CircuitOpenError):
            breaker.admit()

    def test_moves_to_half_open_after_the_reset_window(self, clock) -> None:
        breaker = CircuitBreaker(failure_threshold=1, reset_after=20.0, clock=clock)
        breaker.record_failure()
        assert breaker.state is CircuitState.OPEN
        clock.advance(21.0)
        assert breaker.state is CircuitState.HALF_OPEN
        breaker.admit()

    def test_half_open_closes_after_enough_successes(self, clock) -> None:
        breaker = CircuitBreaker(failure_threshold=1, reset_after=5.0, success_threshold=2, clock=clock)
        breaker.record_failure()
        clock.advance(6.0)
        assert breaker.state is CircuitState.HALF_OPEN
        breaker.record_success()
        breaker.record_success()
        assert breaker.state is CircuitState.CLOSED

    def test_a_failure_while_half_open_reopens_immediately(self, clock) -> None:
        # The probe is the whole point: one failed trial request must not be
        # treated as evidence of recovery.
        breaker = CircuitBreaker(failure_threshold=1, reset_after=5.0, clock=clock)
        breaker.record_failure()
        clock.advance(6.0)
        assert breaker.state is CircuitState.HALF_OPEN
        breaker.record_failure()
        assert breaker.state is CircuitState.OPEN

    def test_reopening_restarts_the_reset_window(self, clock) -> None:
        breaker = CircuitBreaker(failure_threshold=1, reset_after=5.0, clock=clock)
        breaker.record_failure()
        clock.advance(6.0)
        breaker.record_failure()
        clock.advance(1.0)
        assert breaker.state is CircuitState.OPEN

    async def test_run_records_outcomes(self, clock) -> None:
        breaker = CircuitBreaker(failure_threshold=2, clock=clock)

        async def fails() -> None:
            raise RetrievalError("down")

        for _ in range(2):
            with pytest.raises(RetrievalError):
                await breaker.run(fails)
        with pytest.raises(CircuitOpenError):
            await breaker.run(fails)

    async def test_run_returns_the_value_on_success(self, clock) -> None:
        async def ok() -> int:
            return 42

        assert await CircuitBreaker(clock=clock).run(ok) == 42

    def test_thresholds_must_be_positive(self) -> None:
        with pytest.raises(ValidationError):
            CircuitBreaker(failure_threshold=0)

    def test_consecutive_failures_is_observable(self, clock) -> None:
        breaker = CircuitBreaker(clock=clock)
        breaker.record_failure()
        assert breaker.consecutive_failures == 1


class TestRateLimiter:
    def test_allows_up_to_the_burst(self, clock) -> None:
        limiter = RateLimiter(rate_per_second=1.0, burst=5, clock=clock)
        assert all(limiter.try_acquire() for _ in range(5))

    def test_denies_beyond_the_burst(self, clock) -> None:
        limiter = RateLimiter(rate_per_second=1.0, burst=2, clock=clock)
        limiter.try_acquire()
        limiter.try_acquire()
        assert limiter.try_acquire() is False

    def test_refills_over_time(self, clock) -> None:
        limiter = RateLimiter(rate_per_second=10.0, burst=1, clock=clock)
        assert limiter.try_acquire() is True
        assert limiter.try_acquire() is False
        clock.advance(0.2)
        assert limiter.try_acquire() is True

    def test_never_refills_beyond_the_burst(self, clock) -> None:
        # A bucket that accumulates unboundedly while idle lets a client that
        # was quiet for an hour issue an hour's worth of traffic at once.
        limiter = RateLimiter(rate_per_second=10.0, burst=3, clock=clock)
        clock.advance(3600.0)
        assert sum(1 for _ in range(100) if limiter.try_acquire()) == 3

    def test_acquire_raises_when_exhausted(self, clock) -> None:
        limiter = RateLimiter(rate_per_second=1.0, burst=1, clock=clock)
        limiter.acquire()
        with pytest.raises(RateLimitedError):
            limiter.acquire()

    def test_available_is_observable(self, clock) -> None:
        limiter = RateLimiter(rate_per_second=1.0, burst=4, clock=clock)
        limiter.try_acquire()
        assert limiter.available == pytest.approx(3.0)

    def test_configuration_is_validated(self) -> None:
        with pytest.raises(ValidationError):
            RateLimiter(rate_per_second=0.0)
        with pytest.raises(ValidationError):
            RateLimiter(burst=0)


class TestBulkhead:
    async def test_runs_within_the_limit(self) -> None:
        async def work() -> str:
            return "ok"

        assert await Bulkhead(limit=2).run(work) == "ok"

    async def test_bounds_concurrency(self) -> None:
        # The bulkhead is what stops one slow dependency from consuming every
        # worker in the process and taking unrelated endpoints down with it.
        bulkhead = Bulkhead(limit=2, queue_limit=10)
        active = 0
        peak = 0

        async def work() -> None:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1

        await asyncio.gather(*(bulkhead.run(work) for _ in range(8)))
        assert peak <= 2

    async def test_rejects_when_the_queue_is_full(self) -> None:
        # Shedding load is a feature: an unbounded queue converts an overload
        # into unbounded latency, which is worse than a fast, honest failure.
        bulkhead = Bulkhead(limit=1, queue_limit=1)
        started = asyncio.Event()

        async def slow() -> None:
            started.set()
            await asyncio.sleep(0.2)

        running = asyncio.create_task(bulkhead.run(slow))
        await started.wait()
        queued = asyncio.create_task(bulkhead.run(slow))
        await asyncio.sleep(0)

        with pytest.raises(BulkheadFullError):
            await bulkhead.run(slow)

        await asyncio.gather(running, queued)

    async def test_a_failure_releases_the_slot(self) -> None:
        # A slot leaked on the error path bleeds capacity until the process is
        # wedged — and only under failure, so it never shows up in testing.
        bulkhead = Bulkhead(limit=1, queue_limit=1)

        async def fails() -> None:
            raise RetrievalError("down")

        for _ in range(3):
            with pytest.raises(RetrievalError):
                await bulkhead.run(fails)
        assert bulkhead.waiting == 0

    def test_configuration_is_validated(self) -> None:
        with pytest.raises(ValidationError):
            Bulkhead(limit=0)
        with pytest.raises(ValidationError):
            Bulkhead(queue_limit=-1)


class TestResiliencePolicy:
    async def test_passes_a_success_through(self, instant_sleep) -> None:
        policy = ResiliencePolicy(name="dep", retry=RetryPolicy(sleep=instant_sleep))

        async def ok() -> str:
            return "value"

        assert await policy.run(ok) == "value"

    async def test_retries_then_succeeds(self, instant_sleep) -> None:
        policy = ResiliencePolicy(name="dep", retry=RetryPolicy(attempts=3, sleep=instant_sleep))
        calls = 0

        async def flaky() -> str:
            nonlocal calls
            calls += 1
            if calls < 2:
                raise RetrievalError("blip")
            return "value"

        assert await policy.run(flaky) == "value"

    async def test_repeated_failure_opens_the_circuit(self, instant_sleep, clock) -> None:
        # Composition order matters: retries must be counted by the breaker, or
        # a 3-attempt retry against a dead dependency triples the load on it.
        policy = ResiliencePolicy(
            name="dep",
            retry=RetryPolicy(attempts=2, sleep=instant_sleep),
            breaker=CircuitBreaker(failure_threshold=2, clock=clock),
        )

        async def fails() -> None:
            raise RetrievalError("down")

        with pytest.raises((RetrievalError, CircuitOpenError)):
            await policy.run(fails)
        with pytest.raises((RetrievalError, CircuitOpenError)):
            await policy.run(fails)
        assert policy.circuit_state is CircuitState.OPEN
        with pytest.raises(CircuitOpenError):
            await policy.run(fails)

    async def test_enforces_its_timeout(self, instant_sleep) -> None:
        policy = ResiliencePolicy(
            name="dep",
            timeout_seconds=0.01,
            retry=RetryPolicy(attempts=1, sleep=instant_sleep),
        )

        async def slow() -> None:
            await asyncio.sleep(5)

        with pytest.raises(TimeoutError_):
            await policy.run(slow)

    async def test_rate_limits(self, clock, instant_sleep) -> None:
        policy = ResiliencePolicy(
            name="dep",
            retry=RetryPolicy(attempts=1, sleep=instant_sleep),
            limiter=RateLimiter(rate_per_second=1.0, burst=1, clock=clock),
        )

        async def ok() -> str:
            return "value"

        assert await policy.run(ok) == "value"
        with pytest.raises(RateLimitedError):
            await policy.run(ok)

    async def test_recent_outcomes_are_observable(self, instant_sleep) -> None:
        policy = ResiliencePolicy(name="dep", retry=RetryPolicy(attempts=1, sleep=instant_sleep))

        async def ok() -> str:
            return "value"

        await policy.run(ok)
        assert policy.recent_outcomes()
