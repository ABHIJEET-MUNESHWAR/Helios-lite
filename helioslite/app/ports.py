"""Ports: the interfaces the application needs the outside world to satisfy.

These are the *driven* side of the hexagon. They are declared here, in the
layer that consumes them — not in the adapter layer that implements them.
That direction is the whole point of dependency inversion: Postgres implements
an interface the application defined, so the application never learns that
Postgres exists.

``Protocol`` rather than ``ABC`` because these are structural contracts. An
adapter satisfies a port by having the right shape; it does not have to inherit
from anything, which keeps third-party objects and test fakes usable directly.
All are ``runtime_checkable`` so the composition root can assert its wiring.
"""

from __future__ import annotations

from typing import AsyncIterator, Iterable, Mapping, Protocol, Sequence, runtime_checkable

from ..domain.agent import LanguageModel  # re-exported: the model is a port too
from ..domain.documents import Chunk, SourceFile
from ..domain.events import EventEnvelope

__all__ = [
    "ChunkRepository",
    "EventPublisher",
    "EventSubscriber",
    "CachePort",
    "RepositoryReader",
    "LanguageModel",
    "Clock",
]


@runtime_checkable
class Clock(Protocol):
    """Time, injected.

    Anything that reads the wall clock directly is untestable without sleeping,
    and a test suite that sleeps is a test suite that gets skipped.
    """

    def now(self) -> float: ...


@runtime_checkable
class ChunkRepository(Protocol):
    """Durable storage for chunks.

    Note ``list_paths`` and ``count``: they exist so the service can answer
    "what do you know about?" without loading the corpus. A repository that can
    only return whole objects forces the application to page through everything
    to compute a number.
    """

    async def upsert_many(self, chunks: Sequence[Chunk]) -> int: ...

    async def get(self, chunk_id: str) -> Chunk | None: ...

    async def get_many(self, chunk_ids: Sequence[str]) -> tuple[Chunk, ...]: ...

    async def by_path(self, repository: str, path: str) -> tuple[Chunk, ...]: ...

    async def list_paths(self, repository: str, *, prefix: str = "", limit: int = 200) -> tuple[str, ...]: ...

    async def count(self, repository: str | None = None) -> int: ...

    async def delete_repository(self, repository: str) -> int: ...

    async def iter_all(self, repository: str | None = None) -> AsyncIterator[Chunk]: ...


@runtime_checkable
class EventPublisher(Protocol):
    async def publish(self, envelope: EventEnvelope) -> None: ...

    async def publish_all(self, envelopes: Iterable[EventEnvelope]) -> None: ...


@runtime_checkable
class EventSubscriber(Protocol):
    def subscribe(self, *types: str) -> AsyncIterator[EventEnvelope]: ...


@runtime_checkable
class CachePort(Protocol):
    """Read-through cache.

    Values are ``bytes``, not objects: the moment a cache stores live objects it
    becomes impossible to move it out of process, and the in-memory
    implementation starts handing out shared mutable references.
    """

    async def get(self, key: str) -> bytes | None: ...

    async def set(self, key: str, value: bytes, *, ttl_seconds: int | None = None) -> None: ...

    async def invalidate(self, prefix: str) -> int: ...


@runtime_checkable
class RepositoryReader(Protocol):
    """Source of files to index — a checkout, a tarball, or a fixture."""

    @property
    def repository(self) -> str: ...

    @property
    def revision(self) -> str: ...

    async def files(self, *, include: Sequence[str] = (), exclude: Sequence[str] = ()) -> AsyncIterator[SourceFile]: ...

    async def read(self, path: str) -> SourceFile | None: ...


@runtime_checkable
class MetricsSink(Protocol):
    """Narrow metrics seam so the domain never imports prometheus_client."""

    def counter(self, name: str, labels: Mapping[str, str] | None = None, value: float = 1.0) -> None: ...

    def observe(self, name: str, value: float, labels: Mapping[str, str] | None = None) -> None: ...

    def gauge(self, name: str, value: float, labels: Mapping[str, str] | None = None) -> None: ...
