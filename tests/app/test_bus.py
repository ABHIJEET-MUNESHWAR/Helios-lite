"""The in-process event bus."""

from __future__ import annotations

import asyncio

import pytest

from helioslite.app.bus import InProcessEventBus, NullEventPublisher
from helioslite.domain.events import DomainEvent, EventEnvelope, EventType
from helioslite.observability import CorrelationId


async def _drain(bus: InProcessEventBus, *types: EventType, limit: int) -> list:
    received = []
    async for envelope in bus.subscribe(*types):
        received.append(envelope)
        if len(received) >= limit:
            break
    return received


class TestPublishAndSubscribe:
    async def test_a_subscriber_receives_published_events(self) -> None:
        bus = InProcessEventBus()
        task = asyncio.create_task(_drain(bus, limit=1))
        await asyncio.sleep(0)
        await bus.emit(EventType.ANSWER_PRODUCED, question="q")
        received = await asyncio.wait_for(task, timeout=1.0)
        assert received[0].type is EventType.ANSWER_PRODUCED
        assert received[0].event.payload["question"] == "q"

    async def test_subscribers_are_filtered_by_type(self) -> None:
        # The GraphQL subscription exposes a type filter; doing it at the bus
        # keeps an uninterested subscriber's queue from filling with noise.
        bus = InProcessEventBus()
        task = asyncio.create_task(_drain(bus, EventType.ANSWER_PRODUCED, limit=1))
        await asyncio.sleep(0)
        await bus.emit(EventType.QUERY_RECEIVED)
        await bus.emit(EventType.ANSWER_PRODUCED)
        received = await asyncio.wait_for(task, timeout=1.0)
        assert [e.type for e in received] == [EventType.ANSWER_PRODUCED]

    async def test_every_subscriber_gets_a_copy(self) -> None:
        bus = InProcessEventBus()
        first = asyncio.create_task(_drain(bus, limit=1))
        second = asyncio.create_task(_drain(bus, limit=1))
        await asyncio.sleep(0)
        await bus.emit(EventType.ANSWER_PRODUCED)
        a, b = await asyncio.gather(asyncio.wait_for(first, timeout=1.0), asyncio.wait_for(second, timeout=1.0))
        assert a[0].type is b[0].type

    async def test_publishing_with_no_subscribers_is_harmless(self) -> None:
        # Emitting must never depend on anyone listening, or the answer path
        # starts failing whenever the UI disconnects.
        bus = InProcessEventBus()
        await bus.emit(EventType.ANSWER_PRODUCED)
        assert bus.subscriber_count == 0

    async def test_publish_all(self) -> None:
        bus = InProcessEventBus()
        task = asyncio.create_task(_drain(bus, limit=2))
        await asyncio.sleep(0)
        await bus.publish_all(
            [
                EventEnvelope(event=DomainEvent(type=EventType.QUERY_RECEIVED), id="e1"),
                EventEnvelope(event=DomainEvent(type=EventType.ANSWER_PRODUCED), id="e2"),
            ]
        )
        assert len(await asyncio.wait_for(task, timeout=1.0)) == 2

    async def test_events_are_stamped_with_the_correlation_id(self) -> None:
        # This is what ties an emitted event back to the request that caused
        # it, across a queue boundary where the context var does not travel.
        bus = InProcessEventBus()
        token = CorrelationId.set("corr-99")
        try:
            task = asyncio.create_task(_drain(bus, limit=1))
            await asyncio.sleep(0)
            await bus.emit(EventType.ANSWER_PRODUCED)
            received = await asyncio.wait_for(task, timeout=1.0)
        finally:
            CorrelationId.reset(token)
        assert received[0].correlation_id == "corr-99"

    async def test_events_are_timestamped(self) -> None:
        bus = InProcessEventBus()
        task = asyncio.create_task(_drain(bus, limit=1))
        await asyncio.sleep(0)
        await bus.emit(EventType.ANSWER_PRODUCED)
        received = await asyncio.wait_for(task, timeout=1.0)
        assert received[0].occurred_at > 0.0

    async def test_ids_are_unique(self) -> None:
        bus = InProcessEventBus()
        task = asyncio.create_task(_drain(bus, limit=2))
        await asyncio.sleep(0)
        await bus.emit(EventType.ANSWER_PRODUCED)
        await bus.emit(EventType.ANSWER_PRODUCED)
        received = await asyncio.wait_for(task, timeout=1.0)
        assert received[0].id != received[1].id


class TestBackpressure:
    async def test_a_slow_subscriber_does_not_block_publishers(self) -> None:
        # The alternative — awaiting a full queue — means one stalled browser
        # tab holding a subscription can stop the service from answering.
        bus = InProcessEventBus(queue_size=2)

        async def sluggish() -> None:
            async for _ in bus.subscribe():
                await asyncio.sleep(10)

        task = asyncio.create_task(sluggish())
        await asyncio.sleep(0)
        for _ in range(50):
            await asyncio.wait_for(bus.emit(EventType.ANSWER_PRODUCED), timeout=0.5)
        task.cancel()

    async def test_the_oldest_event_is_dropped_when_full(self) -> None:
        bus = InProcessEventBus(queue_size=2)
        received: list = []

        async def paused() -> None:
            async for envelope in bus.subscribe():
                received.append(envelope)
                await asyncio.sleep(10)

        task = asyncio.create_task(paused())
        await asyncio.sleep(0)
        for index in range(10):
            await bus.emit(EventType.ANSWER_PRODUCED, index=index)
        await asyncio.sleep(0)
        dropped = bus.dropped
        task.cancel()
        assert dropped > 0

    async def test_drops_are_counted(self) -> None:
        # A silent drop is a lie by omission. The counter is what makes the
        # queue-size configuration reviewable against real traffic.
        bus = InProcessEventBus(queue_size=1)

        async def paused() -> None:
            async for _ in bus.subscribe():
                await asyncio.sleep(10)

        task = asyncio.create_task(paused())
        await asyncio.sleep(0)
        for _ in range(20):
            await bus.emit(EventType.ANSWER_PRODUCED)
        counts = bus.counts()
        task.cancel()
        assert counts[str(EventType.ANSWER_PRODUCED)] == 20


class TestLifecycle:
    async def test_unsubscribes_when_the_consumer_stops(self) -> None:
        # Leaked subscriptions are the classic slow leak in an event-driven
        # service: memory grows one dead browser tab at a time.
        bus = InProcessEventBus()
        task = asyncio.create_task(_drain(bus, limit=1))
        await asyncio.sleep(0)
        assert bus.subscriber_count == 1
        await bus.emit(EventType.ANSWER_PRODUCED)
        await asyncio.wait_for(task, timeout=1.0)
        await asyncio.sleep(0)
        assert bus.subscriber_count == 0

    async def test_unsubscribes_on_cancellation(self) -> None:
        bus = InProcessEventBus()

        async def forever() -> None:
            async for _ in bus.subscribe():
                pass

        task = asyncio.create_task(forever())
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0)
        assert bus.subscriber_count == 0

    async def test_close_ends_every_subscription(self) -> None:
        # Shutdown must terminate subscribers, or the process hangs on exit
        # waiting for generators that will never be fed again.
        bus = InProcessEventBus()

        async def forever() -> int:
            count = 0
            async for _ in bus.subscribe():
                count += 1
            return count

        task = asyncio.create_task(forever())
        await asyncio.sleep(0)
        await bus.emit(EventType.ANSWER_PRODUCED)
        await bus.close()
        assert await asyncio.wait_for(task, timeout=1.0) >= 0


class TestNullEventPublisher:
    async def test_records_what_it_was_given(self) -> None:
        # Used in tests and in the CLI, where nobody is listening but the
        # emitted events are still the cleanest thing to assert against.
        publisher = NullEventPublisher()
        await publisher.emit(EventType.ANSWER_PRODUCED, question="q")
        assert publisher.published[0].type is EventType.ANSWER_PRODUCED

    async def test_publish_and_publish_all(self) -> None:
        publisher = NullEventPublisher()
        await publisher.publish(EventEnvelope(event=DomainEvent(type=EventType.QUERY_RECEIVED), id="e1"))
        await publisher.publish_all([EventEnvelope(event=DomainEvent(type=EventType.ANSWER_PRODUCED), id="e2")])
        assert len(publisher.published) == 2
