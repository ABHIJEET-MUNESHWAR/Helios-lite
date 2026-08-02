"""Domain events.

The system is event-driven at its seams: indexing, retrieval and answering emit
facts, and whoever cares subscribes. Events are past-tense, immutable, and
carry the identifiers needed to correlate them — never object references, which
would make an event impossible to serialise and impossible to replay.

Every event is wrapped in an :class:`EventEnvelope` carrying an id, a
correlation id and a timestamp, so a single question can be traced from ingress
through every tool call to the final answer across process boundaries.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

__all__ = ["EventType", "DomainEvent", "EventEnvelope", "new_event_id"]


class EventType(StrEnum):
    REPOSITORY_INDEXED = "repository.indexed"
    CHUNKS_INDEXED = "chunks.indexed"
    INDEX_FAILED = "index.failed"
    QUERY_RECEIVED = "query.received"
    RETRIEVAL_COMPLETED = "retrieval.completed"
    TOOL_INVOKED = "tool.invoked"
    ANSWER_PRODUCED = "answer.produced"
    ANSWER_REFUSED = "answer.refused"
    BUDGET_EXHAUSTED = "budget.exhausted"
    EVALUATION_COMPLETED = "evaluation.completed"


def new_event_id() -> str:
    """UUIDv4 hex.

    Not v7: these ids are correlation keys, never sort keys or database primary
    keys, so the time-ordering v7 buys would only leak timing information for
    no benefit.
    """
    return uuid.uuid4().hex


@dataclass(frozen=True, slots=True)
class DomainEvent:
    """A fact that has already happened.

    Deliberately one type with a ``type`` discriminator rather than a class per
    event. A closed hierarchy of twelve near-identical dataclasses would need a
    serialiser branch each; this needs none, and the payload is validated at the
    boundary where it is produced.
    """

    type: EventType
    payload: dict[str, Any] = field(default_factory=dict)

    def with_payload(self, **extra: Any) -> DomainEvent:
        return DomainEvent(type=self.type, payload={**self.payload, **extra})


@dataclass(frozen=True, slots=True)
class EventEnvelope:
    """Transport metadata around an event."""

    event: DomainEvent
    id: str = field(default_factory=new_event_id)
    correlation_id: str = ""
    occurred_at: float = 0.0
    source: str = "helioslite"

    @property
    def type(self) -> EventType:
        return self.event.type

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": str(self.event.type),
            "correlation_id": self.correlation_id,
            "occurred_at": self.occurred_at,
            "source": self.source,
            "payload": asdict(self.event)["payload"],
        }
