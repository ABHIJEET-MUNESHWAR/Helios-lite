"""The error hierarchy.

One root per failure *class*, not per call site. Callers that want to react to
a category catch the base; callers that want to react to a specific cause catch
the leaf. Every error carries enough structure for a log line to be actionable
without string-parsing the message.

The one distinction that matters operationally is :attr:`HeliosError.retryable`.
The resilience layer reads it to decide whether a retry could possibly help, so
misclassifying an error here turns into either a silent data loss (a transient
failure treated as permanent) or a self-inflicted denial of service (a
permanent failure retried forever).
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "HeliosError",
    "ConfigurationError",
    "ValidationError",
    "NotFoundError",
    "IndexError_",
    "RetrievalError",
    "ToolError",
    "ToolNotFoundError",
    "ToolTimeoutError",
    "BudgetExceededError",
    "AgentLoopError",
    "GroundingError",
    "UpstreamError",
    "TimeoutError_",
    "CircuitOpenError",
    "RateLimitedError",
    "BulkheadFullError",
]


class HeliosError(Exception):
    """Root of every error this system raises deliberately.

    An exception that is not a subclass of this is a bug, not a condition.
    """

    #: Whether an identical retry could plausibly succeed. Consumed by the
    #: retry policy; see :mod:`helioslite.resilience`.
    retryable: bool = False

    #: A stable, machine-readable code. Exposed over GraphQL so a client can
    #: branch on the cause without matching on human-readable prose that we
    #: reserve the right to reword.
    code: str = "INTERNAL"

    def __init__(self, message: str, **context: Any) -> None:
        super().__init__(message)
        self.message = message
        self.context: dict[str, Any] = context

    def as_dict(self) -> dict[str, Any]:
        """A log- and API-friendly projection.

        Deliberately excludes the traceback: a stack trace belongs in the log
        sink, never in a response body.
        """
        return {
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
            **({"context": self.context} if self.context else {}),
        }

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"{type(self).__name__}(code={self.code!r}, message={self.message!r})"


class ConfigurationError(HeliosError):
    """Invalid configuration. Raised at start-up, never mid-request.

    Failing here is the whole point: a service that boots with a nonsensical
    setting and discovers it three hours later under load is strictly worse
    than one that refuses to start.
    """

    code = "CONFIGURATION"


class ValidationError(HeliosError):
    """The caller sent something the domain cannot accept."""

    code = "VALIDATION"


class NotFoundError(HeliosError):
    """A referenced entity does not exist."""

    code = "NOT_FOUND"


class IndexError_(HeliosError):
    """The index is missing, empty, or inconsistent with the corpus.

    Named with a trailing underscore so it cannot shadow the builtin
    ``IndexError`` for anyone doing ``from ... import *``.
    """

    code = "INDEX"


class RetrievalError(HeliosError):
    """Retrieval could not produce candidates."""

    code = "RETRIEVAL"
    retryable = True


class ToolError(HeliosError):
    """A tool invoked by the agent failed."""

    code = "TOOL"


class ToolNotFoundError(ToolError):
    """The model asked for a tool that does not exist.

    Common and *expected*: this is fed back to the model as an observation
    rather than aborting the run, because a model that picks a wrong tool name
    usually recovers on the next step when told so.
    """

    code = "TOOL_NOT_FOUND"


class ToolTimeoutError(ToolError):
    """A tool exceeded its per-call deadline."""

    code = "TOOL_TIMEOUT"
    retryable = True


class BudgetExceededError(HeliosError):
    """The run hit its step, token or wall-clock ceiling.

    Not retryable: retrying an exhausted budget with the same budget produces
    the same exhaustion, more slowly.
    """

    code = "BUDGET_EXCEEDED"


class AgentLoopError(HeliosError):
    """The agent loop cannot make progress — usually a repeated action cycle."""

    code = "AGENT_LOOP"


class GroundingError(HeliosError):
    """An answer could not be tied back to retrieved evidence.

    This is a *refusal*, not a crash. Returning an ungrounded answer is the one
    failure mode this system exists to prevent.
    """

    code = "UNGROUNDED"


class UpstreamError(HeliosError):
    """A dependency (model provider, database, cache) failed."""

    code = "UPSTREAM"

    def __init__(self, message: str, *, status: int | None = None, **context: Any) -> None:
        super().__init__(message, **({"status": status} if status is not None else {}), **context)
        self.status = status
        # 408 and 429 are explicit "try again" signals; 5xx means the far side
        # is broken in a way that is often momentary. Every other 4xx is the
        # caller's fault and will fail identically forever.
        self.retryable = status is None or status == 408 or status == 429 or status >= 500


class TimeoutError_(HeliosError):
    """An operation exceeded its deadline.

    Trailing underscore to avoid shadowing the builtin.
    """

    code = "TIMEOUT"
    retryable = True


class CircuitOpenError(HeliosError):
    """The circuit breaker refused the call without attempting it."""

    code = "CIRCUIT_OPEN"
    # Deliberately *not* retryable. Retrying a breaker rejection immediately is
    # how a breaker gets defeated by the code that was supposed to respect it.
    retryable = False


class RateLimitedError(HeliosError):
    """A local rate limiter refused the call."""

    code = "RATE_LIMITED"
    retryable = True


class BulkheadFullError(HeliosError):
    """The concurrency bulkhead is saturated.

    Shedding load here is a feature: an unbounded queue in front of a saturated
    resource converts a latency problem into a memory problem.
    """

    code = "BULKHEAD_FULL"
    retryable = True
