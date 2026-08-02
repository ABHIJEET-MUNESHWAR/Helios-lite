"""Indexing: turning a repository into a searchable corpus."""

from __future__ import annotations

import pytest

from helioslite.adapters.synthetic import SyntheticRepositoryReader
from helioslite.app.dto import IndexRequest
from helioslite.app.indexing import DEFAULT_EXCLUDES, IndexingConfig, IndexingService, _excluded
from helioslite.domain.documents import SourceFile
from helioslite.domain.events import EventType


class TestExclusionRules:
    @pytest.mark.parametrize(
        "path",
        [
            "node_modules/react/index.js",
            ".git/config",
            "target/debug/build.rs",
            "dist/bundle.js",
            "__pycache__/mod.cpython-312.pyc",
            ".venv/lib/site.py",
        ],
    )
    def test_default_excludes_cover_build_output(self, path: str) -> None:
        # Indexing `node_modules` does not just waste time; it floods retrieval
        # with third-party code that outnumbers the repository ten to one.
        assert _excluded(path, (), DEFAULT_EXCLUDES) is True

    def test_source_files_are_kept(self) -> None:
        assert _excluded("src/auth.py", (), DEFAULT_EXCLUDES) is False

    def test_an_include_filter_restricts_the_set(self) -> None:
        assert _excluded("src/auth.py", ("src/*",), ()) is False
        assert _excluded("docs/guide.md", ("src/*",), ()) is True

    def test_exclusions_beat_inclusions(self) -> None:
        # The safe precedence: an explicit "never index this" must not be
        # overridden by a broad glob somebody added later.
        assert _excluded("src/generated/api.py", ("src/*",), ("*/generated/*",)) is True

    def test_no_filters_means_index_everything(self) -> None:
        assert _excluded("anything.txt", (), ()) is False


class TestIndexingService:
    async def test_indexes_the_demo_repository(self, indexing: IndexingService, reader) -> None:
        result = await indexing.index(reader, IndexRequest(repository="example-service"))
        assert result.files_indexed == 5
        assert result.chunks_indexed > 0
        assert indexing.chunk_count == result.chunks_indexed

    async def test_both_indexes_are_populated(self, indexing: IndexingService, reader) -> None:
        # A chunk in the lexical index but not the semantic one is invisible to
        # half of retrieval, and nothing else would ever notice.
        await indexing.index(reader, IndexRequest(repository="example-service"))
        assert indexing.lexical.size == indexing.semantic.size

    async def test_chunks_are_persisted_to_the_repository(self, indexing: IndexingService, reader, repository) -> None:
        await indexing.index(reader, IndexRequest(repository="example-service"))
        assert await repository.count() == indexing.chunk_count

    async def test_reports_chunks_per_file(self, indexing: IndexingService, reader) -> None:
        result = await indexing.index(reader, IndexRequest(repository="example-service"))
        assert result.chunks_per_file > 0

    async def test_records_its_duration(self, indexing: IndexingService, reader) -> None:
        result = await indexing.index(reader, IndexRequest(repository="example-service"))
        assert result.duration_seconds >= 0.0

    async def test_emits_lifecycle_events(self, indexing: IndexingService, reader, events) -> None:
        await indexing.index(reader, IndexRequest(repository="example-service"))
        emitted = events.counts()
        assert str(EventType.REPOSITORY_INDEXED) in emitted
        assert str(EventType.CHUNKS_INDEXED) in emitted

    async def test_reindexing_replaces_rather_than_duplicates(self, indexing: IndexingService, reader) -> None:
        # Without delete-before-index, every redeploy doubles the corpus and
        # retrieval starts returning the same chunk several times over.
        first = await indexing.index(reader, IndexRequest(repository="example-service", replace=True))
        second = await indexing.index(reader, IndexRequest(repository="example-service", replace=True))
        assert first.chunks_indexed == second.chunks_indexed
        assert indexing.chunk_count == second.chunks_indexed

    async def test_include_filters_are_applied(self, indexing: IndexingService, reader) -> None:
        result = await indexing.index(reader, IndexRequest(repository="example-service", include=("src/*",)))
        assert result.files_indexed < 5

    async def test_exclude_filters_are_applied(self, indexing: IndexingService, reader) -> None:
        result = await indexing.index(reader, IndexRequest(repository="example-service", exclude=("*.md",)))
        assert result.files_indexed == 4

    async def test_indexing_nothing_is_not_an_error(self, indexing: IndexingService, reader) -> None:
        # An over-narrow filter is a configuration mistake, not a crash. The
        # empty result is the signal.
        result = await indexing.index(reader, IndexRequest(repository="example-service", include=("no/such/path/*",)))
        assert result.files_indexed == 0

    async def test_oversized_files_are_skipped(self, events, repository) -> None:
        # A 40 MB vendored bundle would otherwise consume the whole batch and
        # produce chunks nobody will ever want.
        from helioslite.domain.lexical import BM25Index
        from helioslite.domain.vectors import HashingEmbedder, VectorIndex

        service = IndexingService(
            lexical=BM25Index(),
            semantic=VectorIndex(embedder=HashingEmbedder(dimensions_=64)),
            repository=repository,
            events=events,
            config=IndexingConfig(max_file_bytes=50),
        )
        reader = SyntheticRepositoryReader(
            files_=(
                SourceFile(path="small.py", content="x = 1"),
                SourceFile(path="huge.py", content="y = 2\n" * 5000),
            ),
            repository_="tiny",
        )
        result = await service.index(reader, IndexRequest(repository="tiny"))
        assert result.files_indexed == 1

    async def test_index_files_accepts_a_list(self, indexing: IndexingService) -> None:
        count = await indexing.index_files(
            [SourceFile(path="a.py", content="def f():\n    return 1\n", repository="r")]
        )
        assert count > 0
        assert indexing.chunk_count == count

    async def test_document_count_tracks_distinct_paths(self, indexing: IndexingService, reader) -> None:
        await indexing.index(reader, IndexRequest(repository="example-service"))
        assert indexing.document_count == 5

    async def test_batching_does_not_change_the_result(self, events, repository, reader) -> None:
        # Batch size is a memory/throughput dial. If it changed the corpus,
        # tuning it in production would silently change every answer.
        from helioslite.domain.lexical import BM25Index
        from helioslite.domain.vectors import HashingEmbedder, VectorIndex

        counts = []
        for batch_size in (1, 4, 1000):
            service = IndexingService(
                lexical=BM25Index(),
                semantic=VectorIndex(embedder=HashingEmbedder(dimensions_=64)),
                repository=repository,
                events=events,
                config=IndexingConfig(batch_size=batch_size, workers=2),
            )
            result = await service.index(reader, IndexRequest(repository="example-service"))
            counts.append(result.chunks_indexed)
        assert len(set(counts)) == 1


class TestIndexingConfig:
    def test_defaults_are_sane(self) -> None:
        config = IndexingConfig()
        assert config.workers >= 1
        assert config.batch_size >= 1
