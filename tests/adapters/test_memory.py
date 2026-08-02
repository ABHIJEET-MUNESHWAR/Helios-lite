"""In-memory adapters: the chunk repository and the TTL cache."""

from __future__ import annotations

import pytest

from helioslite.adapters.memory import InMemoryCache, InMemoryChunkRepository, SystemClock
from helioslite.domain.documents import Chunk


class _StubClock:
    """A clock the cache can read, with time under the test's control.

    The cache reads ``wall()``; driving it by hand keeps TTL tests free of
    real sleeps, which are both slow and flaky.
    """

    def __init__(self) -> None:
        self._t = 1_700_000_000.0

    def wall(self) -> float:
        return self._t

    def now(self) -> float:
        return self._t

    def advance(self, seconds: float) -> None:
        self._t += seconds


class TestSystemClock:
    def test_monotonic_time_never_goes_backwards(self) -> None:
        # Durations computed from wall time go negative across an NTP step,
        # which then poisons every latency histogram that consumes them.
        clock = SystemClock()
        first = clock.now()
        assert clock.now() >= first

    def test_wall_time_is_a_unix_timestamp(self) -> None:
        assert SystemClock().wall() > 1_600_000_000


class TestChunkRepository:
    async def test_upsert_returns_the_count(self, chunks) -> None:
        repo = InMemoryChunkRepository()
        assert await repo.upsert_many(chunks) == len(chunks)

    async def test_upsert_is_idempotent(self, chunks) -> None:
        # Re-indexing must not duplicate. Otherwise every redeploy doubles the
        # corpus and retrieval starts returning the same chunk repeatedly.
        repo = InMemoryChunkRepository()
        await repo.upsert_many(chunks)
        await repo.upsert_many(chunks)
        assert await repo.count() == len(chunks)

    async def test_get_returns_none_for_an_unknown_id(self) -> None:
        assert await InMemoryChunkRepository().get("nope") is None

    async def test_get_round_trips(self, chunks) -> None:
        repo = InMemoryChunkRepository()
        await repo.upsert_many(chunks)
        assert (await repo.get(chunks[0].id)) == chunks[0]

    async def test_get_many_skips_unknown_ids(self, chunks) -> None:
        # A caller resolving a stale id list must get back what still exists,
        # not a KeyError that fails the whole request.
        repo = InMemoryChunkRepository()
        await repo.upsert_many(chunks)
        found = await repo.get_many([chunks[0].id, "missing"])
        assert len(found) == 1

    async def test_by_path_is_scoped_to_the_repository(self, chunks) -> None:
        repo = InMemoryChunkRepository()
        await repo.upsert_many(chunks)
        path = chunks[0].path
        assert await repo.by_path(chunks[0].repository, path)
        assert await repo.by_path("other-repo", path) == ()

    async def test_list_paths_is_deduplicated(self, chunks) -> None:
        repo = InMemoryChunkRepository()
        await repo.upsert_many(chunks)
        paths = await repo.list_paths(chunks[0].repository)
        assert len(paths) == len(set(paths))

    async def test_list_paths_honours_the_prefix(self, chunks) -> None:
        repo = InMemoryChunkRepository()
        await repo.upsert_many(chunks)
        assert all(p.startswith("src/") for p in await repo.list_paths(chunks[0].repository, prefix="src/"))

    async def test_list_paths_honours_the_limit(self, chunks) -> None:
        repo = InMemoryChunkRepository()
        await repo.upsert_many(chunks)
        assert len(await repo.list_paths(chunks[0].repository, limit=2)) <= 2

    async def test_count_can_be_scoped(self, chunks) -> None:
        repo = InMemoryChunkRepository()
        await repo.upsert_many(chunks)
        assert await repo.count(chunks[0].repository) == len(chunks)
        assert await repo.count("nobody") == 0

    async def test_delete_repository_removes_only_that_repository(self, chunks) -> None:
        # Cross-tenant deletion is the worst possible bug in a multi-repo
        # index: silent, total, and unrecoverable.
        repo = InMemoryChunkRepository()
        await repo.upsert_many(chunks)
        other = Chunk(
            id="other-1",
            repository="other-repo",
            path="x.py",
            content="x = 1",
            span=chunks[0].span,
            language=chunks[0].language,
            revision=chunks[0].revision,
        )
        await repo.upsert_many([other])
        removed = await repo.delete_repository(chunks[0].repository)
        assert removed == len(chunks)
        assert await repo.count() == 1

    async def test_deleting_an_unknown_repository_is_a_no_op(self) -> None:
        assert await InMemoryChunkRepository().delete_repository("ghost") == 0

    async def test_iter_all_streams_every_chunk(self, chunks) -> None:
        # Streaming rather than materialising: a full corpus does not fit in
        # memory twice, and the evaluation harness walks the whole thing.
        repo = InMemoryChunkRepository()
        await repo.upsert_many(chunks)
        seen = [chunk async for chunk in repo.iter_all()]
        assert len(seen) == len(chunks)

    async def test_iter_all_can_be_scoped(self, chunks) -> None:
        repo = InMemoryChunkRepository()
        await repo.upsert_many(chunks)
        seen = [chunk async for chunk in repo.iter_all("nobody")]
        assert seen == []

    async def test_upserting_nothing_is_allowed(self) -> None:
        assert await InMemoryChunkRepository().upsert_many([]) == 0


class TestCache:
    async def test_get_misses_on_an_unknown_key(self) -> None:
        assert await InMemoryCache().get("nope") is None

    async def test_set_then_get_round_trips(self) -> None:
        cache = InMemoryCache()
        await cache.set("k", b"v")
        assert await cache.get("k") == b"v"

    async def test_entries_expire(self) -> None:
        # A cache that never expires is not a cache, it is a memory leak that
        # serves stale answers.
        clock = _StubClock()
        cache = InMemoryCache(clock=clock)
        await cache.set("k", b"v", ttl_seconds=10)
        clock.advance(11)
        assert await cache.get("k") is None

    async def test_an_entry_survives_until_its_ttl(self) -> None:
        clock = _StubClock()
        cache = InMemoryCache(clock=clock)
        await cache.set("k", b"v", ttl_seconds=10)
        clock.advance(9)
        assert await cache.get("k") == b"v"

    async def test_invalidate_by_prefix(self) -> None:
        cache = InMemoryCache()
        await cache.set("repo:a:1", b"1")
        await cache.set("repo:a:2", b"2")
        await cache.set("repo:b:1", b"3")
        assert await cache.invalidate("repo:a") == 2
        assert await cache.get("repo:b:1") == b"3"

    async def test_invalidating_nothing_is_a_no_op(self) -> None:
        assert await InMemoryCache().invalidate("nothing") == 0

    async def test_size_reflects_stored_entries(self) -> None:
        cache = InMemoryCache()
        await cache.set("a", b"1")
        await cache.set("b", b"2")
        assert cache.size == 2

    async def test_hit_rate_starts_neutral(self) -> None:
        # Dividing by a zero request count would crash the metrics endpoint on
        # a freshly started process — exactly when it is scraped first.
        assert InMemoryCache().hit_rate == 0.0

    async def test_hit_rate_tracks_hits_and_misses(self) -> None:
        cache = InMemoryCache()
        await cache.set("k", b"v")
        await cache.get("k")
        await cache.get("missing")
        assert cache.hit_rate == pytest.approx(0.5)

    async def test_overwriting_a_key_replaces_the_value(self) -> None:
        cache = InMemoryCache()
        await cache.set("k", b"old")
        await cache.set("k", b"new")
        assert await cache.get("k") == b"new"
