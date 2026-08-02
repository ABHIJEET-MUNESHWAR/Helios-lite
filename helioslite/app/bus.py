"""In-process event bus with topic filtering and bounded subscriber queues.

Two properties make this safe to leave running in production:

**A slow subscriber cannot block a publisher.** Each subscriber owns a bounded
queue; when it fills, the *oldest* event is dropped and a counter increments.
Back-pressuring the publisher would mean a stalled dashboard websocket could
stall indexing, which trades a cosmetic problem for an outage.

**A failing subscriber cannot break a publish.** Delivery is per-subscriber and
exceptions are swallowed into a log line, because publishing a fact should never
depend on everyone's willingness to hear it.

This is deliberately in-process. The port is what matters; swapping in NATS or
Redis Streams later is an adapter, not a rewrite.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from typing import AsyncIterator, Iterable

from ..domain.events import DomainEvent, EventEnvelope, EventType
from ..observability.logging import CorrelationId, get_logger
from ..observability.metrics import METRICS

__all__ = ["InProcessEventBus", "Subscription"]

_logger = get_logger("helioslite.bus")

#: Sentinel pushed to wake a subscriber that is being closed.
_CLOSED = object()


# ``eq=False`` keeps the default identity hash. Subscriptions are held in a set
# and mutate (``dropped`` is a counter), so value equality would make them
# unhashable and two structurally identical subscribers indistinguishable —
# unsubscribing one would silently remove the other.
@dataclass(slots=True, eq=False)
class Subscription:
    """One consumer's view of the stream."""

    types: frozenset[EventType]
    queue: asyncio.Queue[object]
    dropped: int = 0

    def wants(self, event_type: EventType) -> bool:
        # An empty filter means "everything" — the common case for a debug
        # stream, and cheaper than enumerating the enum at every subscribe.
        return not self.types or event_type in self.types


@dataclass(slots=True)
class InProcessEventBus:
    """Fan-out publisher/subscriber."""

    queue_size: int = 256
    _subscriptions: set[Subscription] = field(default_factory=set, init=False)
    _counts: dict[EventType, int] = field(default_factory=lambda: defaultdict(int), init=False)

    @property
    def subscriber_count(self) -> int:
        return len(self._subscriptions)

    @property
    def dropped(self) -> int:
        """Events shed across all live subscribers.

        Exported so the queue size can be reviewed against real traffic. A
        silent drop is a lie by omission.
        """
        return sum(subscription.dropped for subscription in self._subscriptions)

    def counts(self) -> dict[str, int]:
        return {str(key): value for key, value in self._counts.items()}

    async def publish(self, envelope: EventEnvelope) -> None:
        self._counts[envelope.type] += 1
        METRICS.events_published_total.labels(type=str(envelope.type)).inc()

        for subscription in list(self._subscriptions):
            if not subscription.wants(envelope.type):
                continue
            try:
                subscription.queue.put_nowait(envelope)
            except asyncio.QueueFull:
                # Drop-oldest: for a live event feed, the newest events are the
                # ones worth having. Drop-newest would freeze a stalled
                # dashboard on ancient state, which looks like a hang.
                subscription.dropped += 1
                try:
                    subscription.queue.get_nowait()
                    subscription.queue.put_nowait(envelope)
                except (asyncio.QueueEmpty, asyncio.QueueFull):  # pragma: no cover - race with a consumer
                    pass
            except Exception as exc:  # pragma: no cover - defensive
                _logger.warning("event delivery failed", extra={"error": str(exc)})

    async def publish_all(self, envelopes: Iterable[EventEnvelope]) -> None:
        for envelope in envelopes:
            await self.publish(envelope)

    async def emit(self, event_type: EventType, **payload: object) -> EventEnvelope:
        """Convenience: build, stamp and publish in one call.

        Stamping the correlation id here rather than at every call site is why
        a trace stays intact — one forgotten argument would otherwise orphan an
        event from its request.
        """
        envelope = EventEnvelope(
            event=DomainEvent(type=event_type, payload=dict(payload)),
            correlation_id=CorrelationId.current(),
            occurred_at=asyncio.get_running_loop().time(),
        )
        await self.publish(envelope)
        return envelope

    async def subscribe(self, *types: EventType) -> AsyncIterator[EventEnvelope]:
        """Consume events until the caller stops iterating.

        Unsubscription happens in ``finally``, so a client that disconnects
        mid-stream — the normal case for a websocket — does not leak a queue
        that the publisher keeps filling forever.
        """
        subscription = Subscription(types=frozenset(types), queue=asyncio.Queue(maxsize=self.queue_size))
        self._subscriptions.add(subscription)
        try:
            while True:
                item = await subscription.queue.get()
                if item is _CLOSED:
                    return
                assert isinstance(item, EventEnvelope)
                yield item
        finally:
            self._subscriptions.discard(subscription)

    async def close(self) -> None:
        """Wake every subscriber so shutdown is not blocked on an idle queue."""
        for subscription in list(self._subscriptions):
            try:
                subscription.queue.put_nowait(_CLOSED)
            except asyncio.QueueFull:  # pragma: no cover - defensive
                pass
        self._subscriptions.clear()


@dataclass(slots=True)
class NullEventPublisher:
    """Discards everything. For unit tests that do not care about events."""

    published: list[EventEnvelope] = field(default_factory=list)

    async def publish(self, envelope: EventEnvelope) -> None:
        self.published.append(envelope)

    async def publish_all(self, envelopes: Iterable[EventEnvelope]) -> None:
        self.published.extend(envelopes)

    async def emit(self, event_type: EventType, **payload: object) -> EventEnvelope:
        envelope = EventEnvelope(event=DomainEvent(type=event_type, payload=dict(payload)))
        await self.publish(envelope)
        return envelope
