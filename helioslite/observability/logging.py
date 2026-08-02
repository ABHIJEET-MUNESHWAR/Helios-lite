"""Structured JSON logging with redaction and correlation.

Two decisions worth stating:

**JSON, always.** Human-readable log lines are a false economy — they are read
by a human once, during development, and by a log aggregator forever afterwards.
A ``grep``-friendly format that is not machine-parseable costs more in the long
run than it ever saves.

**Redaction happens before serialisation, by key.** Scanning a rendered line for
things that look like secrets is unreliable in both directions: it misses
secrets that do not match the pattern and mangles data that does. Matching on
the *key* is exact, and recursing into nested structures catches the common case
where a token is three levels deep inside a request payload.
"""

from __future__ import annotations

import contextvars
import json
import logging
import re
import sys
import traceback
from dataclasses import dataclass
from typing import Any, Mapping

__all__ = [
    "CorrelationId",
    "JsonFormatter",
    "configure_logging",
    "get_logger",
    "redact",
    "SENSITIVE_KEYS",
]

#: Matched against dictionary keys, case-insensitively.
#:
#: The optional prefix group matters: the settings object has a field literally
#: named ``model_api_key``, and a pattern anchored only at the start would let
#: it through untouched. Any key *ending* in a sensitive word is redacted.
#:
#: ``token`` is deliberately excluded from the pluralisable group. In this
#: codebase ``*_tokens`` is always a count — ``agent_max_prompt_tokens``,
#: ``prompt_tokens`` — and redacting those would blank out the usage numbers
#: the cost dashboards are built on while protecting nothing.
_PLURALISABLE = r"secret|password|passwd|cookie|set[_-]cookie|credential|api[_-]?key|private[_-]?key"
_EXACT = r"authorization|auth|token|access[_-]token|refresh[_-]token|session"
SENSITIVE_KEYS = re.compile(
    rf"^(.*[_-])?(?:(?:{_PLURALISABLE})s?|(?:{_EXACT}))$",
    re.IGNORECASE,
)

REDACTED = "[redacted]"

_correlation: contextvars.ContextVar[str] = contextvars.ContextVar("helios_correlation_id", default="")


@dataclass(frozen=True, slots=True)
class CorrelationId:
    """A request-scoped identifier that survives across async boundaries.

    A ``ContextVar`` rather than a thread-local: with asyncio, one thread runs
    many concurrent requests, so a thread-local would happily attach one
    request's id to another's log lines.
    """

    value: str

    @classmethod
    def current(cls) -> str:
        return _correlation.get()

    @classmethod
    def set(cls, value: str) -> contextvars.Token[str]:
        return _correlation.set(value)

    @classmethod
    def reset(cls, token: contextvars.Token[str]) -> None:
        _correlation.reset(token)


def redact(value: Any, *, depth: int = 0, max_depth: int = 6) -> Any:
    """Recursively replace sensitive values.

    Depth-limited, because a self-referential structure would otherwise recurse
    until the stack gives out — and a logger that can crash the process is
    worse than no logger.
    """
    if depth >= max_depth:
        return "[truncated]"
    if isinstance(value, Mapping):
        return {
            key: REDACTED if SENSITIVE_KEYS.match(str(key)) else redact(item, depth=depth + 1, max_depth=max_depth)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact(item, depth=depth + 1, max_depth=max_depth) for item in value]
    return value


class JsonFormatter(logging.Formatter):
    """Renders a record as a single JSON object."""

    #: Attributes ``logging`` puts on every record; anything else was added by
    #: the caller and is therefore structured context worth emitting.
    _RESERVED = frozenset(
        {
            "args",
            "asctime",
            "created",
            "exc_info",
            "exc_text",
            "filename",
            "funcName",
            "levelname",
            "levelno",
            "lineno",
            "module",
            "msecs",
            "message",
            "msg",
            "name",
            "pathname",
            "process",
            "processName",
            "relativeCreated",
            "stack_info",
            "thread",
            "threadName",
            "taskName",
        }
    )

    def __init__(self, service: str = "helioslite") -> None:
        super().__init__()
        self.service = service

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S.%03dZ"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "service": self.service,
            "message": record.getMessage(),
        }

        correlation = CorrelationId.current()
        if correlation:
            payload["correlation_id"] = correlation

        extras = {key: value for key, value in record.__dict__.items() if key not in self._RESERVED}
        if extras:
            payload.update(redact(extras))

        if record.exc_info and record.exc_info[0] is not None:
            exc_type, exc_value, exc_tb = record.exc_info
            payload["error"] = {
                "type": exc_type.__name__,
                "message": str(exc_value),
                # Capped: nobody reads frame 40, and everybody pays to store it.
                "stack": traceback.format_exception(exc_type, exc_value, exc_tb, limit=8),
            }

        # `default=str` rather than raising: a log call must never be the thing
        # that fails a request because someone passed an unserialisable object.
        return json.dumps(payload, default=str, separators=(",", ":"))


def configure_logging(level: str = "INFO", service: str = "helioslite", stream: Any = None) -> None:
    """Install the JSON formatter on the root logger.

    Idempotent: existing handlers are replaced rather than added to, so calling
    this twice (application start-up plus a test fixture) does not double every
    log line.
    """
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    for handler in list(root.handlers):
        root.removeHandler(handler)
    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setFormatter(JsonFormatter(service=service))
    root.addHandler(handler)

    # These two are extremely chatty at INFO and say nothing the application's
    # own access logging does not already say.
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
