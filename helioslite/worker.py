"""Background worker.

Two jobs, both of which would ruin the latency of a request thread:

* **Re-indexing** on a schedule, so the index tracks the repository.
* **Evaluation**, so quality regressions surface from continuous measurement
  rather than from a user complaint.

Run as a separate process (``Dockerfile.worker``) rather than as a task inside
the API. A CPU-heavy re-index in-process would compete with request handling for
the same event loop, and the two have opposite scaling characteristics: the API
scales with traffic, the worker with repository size.
"""

from __future__ import annotations

import asyncio
import signal
import sys
import time
from dataclasses import dataclass, field

from .adapters.synthetic import DEMO_FILES, SyntheticRepositoryReader, eval_suite
from .app.dto import IndexRequest
from .config.settings import Settings, get_settings
from .container import Container, build_container
from .domain.errors import ConfigurationError, HeliosError
from .domain.events import EventType
from .evaluation_harness import DEFAULT_THRESHOLDS, EvaluationHarness
from .observability.logging import get_logger
from .observability.metrics import METRICS

__all__ = ["Worker", "main"]

_logger = get_logger("helioslite.worker")


@dataclass(slots=True)
class Worker:
    """A supervised loop of periodic jobs."""

    container: Container
    reindex_interval_seconds: float = 900.0
    evaluate_interval_seconds: float = 3600.0
    _stopping: asyncio.Event = field(default_factory=asyncio.Event, init=False)

    def stop(self) -> None:
        self._stopping.set()

    async def run(self) -> None:
        await self.container.warm_up()
        # Jobs run concurrently but are supervised together: if one dies, the
        # process exits and the orchestrator restarts it, rather than the
        # worker limping along having silently stopped re-indexing.
        await asyncio.gather(
            self._loop(self.reindex_interval_seconds, self._reindex, "reindex"),
            self._loop(self.evaluate_interval_seconds, self._evaluate, "evaluate"),
        )

    async def _loop(self, interval: float, job, name: str) -> None:
        while not self._stopping.is_set():
            try:
                await job()
            except HeliosError as exc:
                # A failed cycle must not kill the loop. The next tick is a
                # free retry, and the alert fires off the error counter.
                _logger.error("job failed", extra={"job": name, "code": exc.code, "error": exc.message})
            except Exception as exc:  # pragma: no cover - defensive
                _logger.exception("job crashed", extra={"job": name, "error": str(exc)})

            try:
                # Waiting on the stop event rather than sleeping means shutdown
                # is immediate instead of taking up to `interval` seconds.
                await asyncio.wait_for(self._stopping.wait(), timeout=interval)
                return
            except asyncio.TimeoutError:
                continue

    async def _reindex(self) -> None:
        reader = SyntheticRepositoryReader(files_=DEMO_FILES)
        result = await self.container.service.index(
            reader, IndexRequest(repository=reader.repository, revision=reader.revision)
        )
        _logger.info(
            "reindexed",
            extra={"files": result.files_indexed, "chunks": result.chunks_indexed},
        )

    async def _evaluate(self) -> None:
        harness = EvaluationHarness(service=self.container.service)
        report = await harness.run(eval_suite(), label="scheduled")
        passed, failures = report.passed(DEFAULT_THRESHOLDS)
        # Exported before the event is emitted: the gauges are what the alert
        # rules read, and they must be correct even if the bus is saturated and
        # drops the event.
        METRICS.record_evaluation(report.metrics, passed=passed, at=time.time())
        await self.container.events.emit(
            EventType.EVALUATION_COMPLETED,
            label=report.label,
            cases=report.size,
            passed=passed,
            failures=list(failures),
            **{key: round(value, 4) for key, value in report.metrics.items()},
        )
        if not passed:
            # Logged at ERROR so an alert can fire on it. A quality regression
            # that only appears in a dashboard is one nobody sees.
            _logger.error("evaluation below thresholds", extra={"failures": list(failures)})


async def _run(settings: Settings) -> None:
    container = build_container(settings)
    worker = Worker(container=container)

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, worker.stop)
        except NotImplementedError:  # pragma: no cover - Windows
            pass

    try:
        await worker.run()
    finally:
        await container.shutdown()


def main(argv: list[str] | None = None) -> int:
    try:
        settings = get_settings()
    except ConfigurationError as exc:
        print(f"configuration error: {exc.message}", file=sys.stderr)
        return 2
    asyncio.run(_run(settings))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
