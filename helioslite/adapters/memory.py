"""In-memory adapters.

Not just test doubles — this is the default production configuration for a
single-node deployment. A knowledge harness over one repository holds a few
tens of thousands of chunks, which is tens of megabytes; requiring Postgres for
that would be infrastructure for its own sake.

Because they are real implementations of the same ports, the Postgres and Redis
adapters are a configuration switch rather than a migration, and the test suite
exercises the same code paths production does.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Sequence

from ..domain.documents import Chunk

__all__ = ["InMemoryChunkRepository", "InMemoryCache", "SystemClock"]


@dataclass(slots=True)
class SystemClock:
    """The real clock, behind the ``Clock`` port."""

    def now(self) -> float:
        return time.monotonic()

    def wall(self) -> float:
        return time.time()


@dataclass(slots=True)
class InMemoryChunkRepository:
    """Chunks by id, with secondary indexes maintained on write.

    The two auxiliary dicts trade a little memory for the difference between
    O(1) and O(n) on ``by_path`` and ``delete_repository``. Without them,
    clearing a repository before a re-index would scan the entire corpus — an
    operation that runs on every single index request.
    """

    _chunks: dict[str, Chunk] = field(default_factory=dict, init=False)
    _by_repository: dict[str, set[str]] = field(default_factory=dict, init=False)
    _by_path: dict[tuple[str, str], set[str]] = field(default_factory=dict, init=False)

    async def upsert_many(self, chunks: Sequence[Chunk]) -> int:
        for chunk in chunks:
            self._chunks[chunk.id] = chunk
            self._by_repository.setdefault(chunk.repository, set()).add(chunk.id)
            self._by_path.setdefault((chunk.repository, chunk.path), set()).add(chunk.id)
        return len(chunks)

    async def get(self, chunk_id: str) -> Chunk | None:
        return self._chunks.get(chunk_id)

    async def get_many(self, chunk_ids: Sequence[str]) -> tuple[Chunk, ...]:
        return tuple(chunk for cid in chunk_ids if (chunk := self._chunks.get(cid)) is not None)

    async def by_path(self, repository: str, path: str) -> tuple[Chunk, ...]:
        ids = self._by_path.get((repository, path), set())
        return tuple(sorted((self._chunks[i] for i in ids), key=lambda c: c.span.start_line))

    async def list_paths(self, repository: str, *, prefix: str = "", limit: int = 200) -> tuple[str, ...]:
        paths = sorted({path for repo, path in self._by_path if repo == repository and path.startswith(prefix)})
        return tuple(paths[:limit])

    async def count(self, repository: str | None = None) -> int:
        if repository is None:
            return len(self._chunks)
        return len(self._by_repository.get(repository, set()))

    async def delete_repository(self, repository: str) -> int:
        ids = self._by_repository.pop(repository, set())
        for chunk_id in ids:
            self._chunks.pop(chunk_id, None)
        for key in [k for k in self._by_path if k[0] == repository]:
            del self._by_path[key]
        return len(ids)

    async def iter_all(self, repository: str | None = None) -> AsyncIterator[Chunk]:
        # Snapshot the ids first: yielding straight from the live dict would
        # raise "dictionary changed size during iteration" the moment a
        # concurrent index request writes.
        ids = tuple(self._by_repository.get(repository, set())) if repository else tuple(self._chunks)
        for chunk_id in ids:
            chunk = self._chunks.get(chunk_id)
            if chunk is not None:
                yield chunk


@dataclass(slots=True)
class InMemoryCache:
    """TTL cache with lazy expiry.

    Lazy rather than a sweeper task: no background task to supervise or leak,
    and an entry nobody reads costs only the memory it already occupies.
    ``max_entries`` bounds that memory, evicting the oldest insertion — the
    cache is small and uniformly hot, so true LRU accounting would cost more
    than the hit rate it would buy.
    """

    max_entries: int = 10_000
    default_ttl: int = 300
    clock: object = field(default_factory=SystemClock)

    _values: dict[str, tuple[bytes, float]] = field(default_factory=dict, init=False)
    hits: int = field(default=0, init=False)
    misses: int = field(default=0, init=False)

    def _now(self) -> float:
        return self.clock.wall() if hasattr(self.clock, "wall") else time.time()  # type: ignore[attr-defined]

    async def get(self, key: str) -> bytes | None:
        entry = self._values.get(key)
        if entry is None:
            self.misses += 1
            return None
        value, expires_at = entry
        if expires_at and expires_at <= self._now():
            del self._values[key]
            self.misses += 1
            return None
        self.hits += 1
        return value

    async def set(self, key: str, value: bytes, *, ttl_seconds: int | None = None) -> None:
        ttl = self.default_ttl if ttl_seconds is None else ttl_seconds
        if len(self._values) >= self.max_entries and key not in self._values:
            oldest = next(iter(self._values), None)
            if oldest is not None:
                del self._values[oldest]
        # ttl == 0 means "never expire", which is what an immutable, content
        # addressed value wants.
        self._values[key] = (value, self._now() + ttl if ttl > 0 else 0.0)

    async def invalidate(self, prefix: str) -> int:
        keys = [key for key in self._values if key.startswith(prefix)]
        for key in keys:
            del self._values[key]
        return len(keys)

    @property
    def size(self) -> int:
        return len(self._values)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0
