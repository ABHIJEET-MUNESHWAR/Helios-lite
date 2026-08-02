"""The background worker: scheduled re-indexing and the evaluation gate."""

from __future__ import annotations

import asyncio

import pytest

from helioslite.config.settings import Settings
from helioslite.container import build_container
from helioslite.domain.errors import HeliosError
from helioslite.domain.events import EventType
from helioslite.worker import Worker, main


@pytest.fixture
async def worker():
    container = build_container(Settings())
    yield Worker(container=container, reindex_interval_seconds=0.01, evaluate_interval_seconds=0.01)
    await container.shutdown()


class TestJobs:
    async def test_reindex_populates_the_index(self, worker: Worker) -> None:
        await worker._reindex()
        assert worker.container.indexing.chunk_count > 0

    async def test_reindexing_twice_does_not_duplicate(self, worker: Worker) -> None:
        # The worker re-indexes on a schedule forever; a non-idempotent job
        # grows the corpus without bound and degrades retrieval every cycle.
        await worker._reindex()
        first = worker.container.indexing.chunk_count
        await worker._reindex()
        assert worker.container.indexing.chunk_count == first

    async def test_evaluate_emits_a_report(self, worker: Worker) -> None:
        await worker._reindex()
        await worker._evaluate()
        assert worker.container.events.counts()[str(EventType.EVALUATION_COMPLETED)] == 1

    async def test_the_scheduled_evaluation_passes_its_thresholds(self, worker: Worker) -> None:
        # This is the quality gate. If it stops passing, retrieval or grounding
        # has regressed and the alert should fire before a user notices.
        from helioslite.adapters.synthetic import eval_suite
        from helioslite.evaluation_harness import DEFAULT_THRESHOLDS, EvaluationHarness

        await worker._reindex()
        report = await EvaluationHarness(service=worker.container.service).run(eval_suite())
        passed, failures = report.passed(DEFAULT_THRESHOLDS)
        assert passed, failures


class TestLoopResilience:
    async def test_a_failing_job_does_not_kill_the_loop(self, worker: Worker) -> None:
        # The next tick is a free retry. A loop that dies on the first
        # transient failure stops re-indexing silently and forever.
        calls = 0

        async def flaky() -> None:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise HeliosError("transient")
            worker.stop()

        await asyncio.wait_for(worker._loop(0.001, flaky, "flaky"), timeout=2.0)
        assert calls >= 2

    async def test_an_unexpected_exception_is_also_survived(self, worker: Worker) -> None:
        calls = 0

        async def broken() -> None:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("not a domain error")
            worker.stop()

        await asyncio.wait_for(worker._loop(0.001, broken, "broken"), timeout=2.0)
        assert calls >= 2

    async def test_stop_ends_the_loop_immediately(self, worker: Worker) -> None:
        # Waiting on the stop event rather than sleeping is what keeps
        # shutdown from taking a full interval — the difference between a
        # rolling deploy and a stuck pod.
        async def job() -> None:
            worker.stop()

        await asyncio.wait_for(worker._loop(3600.0, job, "quick"), timeout=2.0)

    async def test_stopping_before_the_first_tick_runs_nothing(self, worker: Worker) -> None:
        ran = False

        async def job() -> None:
            nonlocal ran
            ran = True

        worker.stop()
        await asyncio.wait_for(worker._loop(0.001, job, "never"), timeout=2.0)
        assert ran is False

    async def test_run_supervises_both_jobs_and_stops(self, worker: Worker) -> None:
        task = asyncio.create_task(worker.run())
        await asyncio.sleep(0.05)
        worker.stop()
        await asyncio.wait_for(task, timeout=5.0)


class TestEntrypoint:
    def test_a_configuration_error_exits_with_code_two(self, monkeypatch, capsys) -> None:
        # Exiting non-zero with a readable message is what stops an
        # orchestrator from restart-looping a misconfigured worker forever.
        from helioslite.config.settings import reset_settings

        monkeypatch.setenv("HELIOSLITE_PORT", "not-a-port")
        reset_settings()
        try:
            assert main([]) == 2
        finally:
            reset_settings()
        assert "configuration error" in capsys.readouterr().err
