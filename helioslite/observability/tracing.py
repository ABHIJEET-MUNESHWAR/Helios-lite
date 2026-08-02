"""Minimal tracing with an optional OpenTelemetry bridge.

A span here is a context manager that times a block, records an outcome, and
emits a structured log line. If ``opentelemetry-sdk`` is installed the same span
is mirrored into the real tracer; if it is not, everything still works and the
dependency stays optional.

That fallback is the point. Tracing that only functions when a collector is
running is tracing that is absent exactly when a developer is debugging locally
— which is when it would have helped most.
"""

from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

from .logging import CorrelationId, get_logger

__all__ = ["Span", "Tracer", "current_correlation_id", "set_correlation_id", "new_correlation_id"]

_logger = get_logger("helioslite.trace")

try:  # pragma: no cover - exercised only when the extra is installed
    from opentelemetry import trace as _otel_trace

    _OTEL_TRACER: Any | None = _otel_trace.get_tracer("helioslite")
except Exception:  # pragma: no cover - the normal path in this repository
    _OTEL_TRACER = None


def new_correlation_id() -> str:
    return uuid.uuid4().hex


def current_correlation_id() -> str:
    return CorrelationId.current()


def set_correlation_id(value: str | None) -> str:
    """Adopt an inbound id, or mint one.

    Reusing a caller-supplied id is what makes a trace span service boundaries.
    The 128-character cap is a guard against a header used as a smuggling
    channel — an unbounded value copied into every log line is a log-injection
    vector and a storage problem.
    """
    resolved = (value or "").strip()[:128] or new_correlation_id()
    CorrelationId.set(resolved)
    return resolved


@dataclass(slots=True)
class Span:
    """One timed unit of work."""

    name: str
    attributes: dict[str, Any] = field(default_factory=dict)
    started_at: float = 0.0
    ended_at: float = 0.0
    error: str | None = None

    @property
    def duration(self) -> float:
        return max(0.0, self.ended_at - self.started_at)

    def set(self, **attributes: Any) -> None:
        self.attributes.update(attributes)


@dataclass(slots=True)
class Tracer:
    """Creates spans. Injectable clock, as everywhere else in this codebase."""

    service: str = "helioslite"
    clock: Any = time.monotonic

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[Span]:
        span = Span(name=name, attributes=dict(attributes), started_at=self.clock())
        otel_span = _OTEL_TRACER.start_span(name) if _OTEL_TRACER else None
        try:
            yield span
        except Exception as exc:
            span.error = type(exc).__name__
            # Re-raised, always. A tracer that swallows exceptions is a tracer
            # that causes outages.
            raise
        finally:
            span.ended_at = self.clock()
            if otel_span is not None:  # pragma: no cover
                for key, value in span.attributes.items():
                    otel_span.set_attribute(key, value)
                otel_span.end()
            _logger.debug(
                "span",
                extra={
                    "span": span.name,
                    "duration_seconds": round(span.duration, 6),
                    "outcome": span.error or "ok",
                    **span.attributes,
                },
            )
