"""Indexing: files in, searchable indexes out.

The pipeline is ``read → chunk → embed → store``, and every stage is batched.

Concurrency is chosen per stage rather than uniformly, because the stages have
different bottlenecks:

* **Reading** is I/O-bound — plain ``asyncio`` with a bounded semaphore.
* **Chunking** is CPU-bound regex work — pushed to a thread via
  ``asyncio.to_thread`` so it cannot stall the event loop. Threads, not
  processes: chunking a batch takes single-digit milliseconds, which is less
  than the cost of pickling the batch to a subprocess.
* **Embedding** is vectorised NumPy that already releases the GIL — batched so
  the fixed per-call overhead is amortised across hundreds of chunks.

Indexing is idempotent. Chunk ids are content-addressed, so re-indexing an
unchanged file is a no-op and re-indexing a changed one replaces exactly the
chunks that changed.
"""

from __future__ import annotations

import asyncio
import fnmatch
import time
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Sequence

from ..domain.chunking import Chunker, ChunkingPolicy
from ..domain.documents import Chunk, SourceFile
from ..domain.errors import IndexError_, ValidationError
from ..domain.events import EventType
from ..domain.lexical import BM25Index
from ..domain.vectors import VectorIndex
from ..observability.logging import get_logger
from ..observability.metrics import METRICS
from .bus import InProcessEventBus, NullEventPublisher
from .dto import IndexRequest, IndexResult
from .ports import ChunkRepository, RepositoryReader

__all__ = ["IndexingService", "IndexingConfig"]

_logger = get_logger("helioslite.indexing")

#: Always skipped. Vendored dependencies and build output dwarf the source they
#: surround, and indexing them buries real answers under third-party noise.
#: Directory names that are never worth indexing, matched at any depth.
#:
#: Kept as bare names rather than globs because a repo-relative path puts a
#: top-level ``node_modules/react/index.js`` with nothing before it, and a
#: ``*/node_modules/*`` glob silently fails to match exactly the case that
#: matters most.
DEFAULT_EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        "node_modules",
        ".git",
        "target",
        "dist",
        "build",
        "__pycache__",
        ".venv",
        "venv",
        ".next",
        "coverage",
        ".mypy_cache",
        ".pytest_cache",
    }
)

#: Filename globs for generated, minified or binary content.
DEFAULT_EXCLUDES: tuple[str, ...] = (
    "*.min.js",
    "*.lock",
    "*.log",
    "*.png",
    "*.jpg",
    "*.jpeg",
    "*.gif",
    "*.pdf",
    "*.zip",
    "*.tar",
    "*.gz",
    "*.woff",
    "*.woff2",
    "*.ttf",
    "*.so",
    "*.dylib",
    "*.dll",
    "*.class",
    "*.pyc",
)


@dataclass(frozen=True, slots=True)
class IndexingConfig:
    workers: int = 4
    batch_size: int = 256
    max_file_bytes: int = 1_000_000
    policy: ChunkingPolicy = field(default_factory=ChunkingPolicy)

    def __post_init__(self) -> None:
        if self.workers < 1:
            raise ValidationError("workers must be at least 1", workers=self.workers)
        if self.batch_size < 1:
            raise ValidationError("batch_size must be at least 1", batch_size=self.batch_size)


@dataclass(slots=True)
class IndexingService:
    """Builds and maintains the lexical and semantic indexes."""

    lexical: BM25Index
    semantic: VectorIndex
    repository: ChunkRepository
    events: InProcessEventBus | NullEventPublisher = field(default_factory=NullEventPublisher)
    config: IndexingConfig = field(default_factory=IndexingConfig)
    _chunker: Chunker = field(init=False)
    _documents: set[str] = field(default_factory=set, init=False)

    def __post_init__(self) -> None:
        self._chunker = Chunker(self.config.policy)

    @property
    def document_count(self) -> int:
        return len(self._documents)

    @property
    def chunk_count(self) -> int:
        return self.lexical.size

    async def index(self, reader: RepositoryReader, request: IndexRequest) -> IndexResult:
        started = time.monotonic()
        excludes = tuple(request.exclude) + DEFAULT_EXCLUDES
        semaphore = asyncio.Semaphore(self.config.workers)

        files_indexed = 0
        chunks_indexed = 0
        skipped: list[str] = []
        batch: list[SourceFile] = []

        if request.replace:
            # Replace before, not after: a crash mid-index then leaves a
            # partially rebuilt index rather than a doubled one, and a partial
            # index is detectable while a doubled one silently skews every
            # BM25 score.
            removed = await self.repository.delete_repository(request.repository)
            if removed:
                _logger.info("cleared previous index", extra={"repository": request.repository, "chunks": removed})
            self._clear_indexes(request.repository)

        async def flush(pending: list[SourceFile]) -> tuple[int, int]:
            if not pending:
                return 0, 0
            async with semaphore:
                chunks = await asyncio.to_thread(self._chunk_batch, tuple(pending))
            await self._store(chunks)
            return len(pending), len(chunks)

        try:
            async for source in reader.files(include=tuple(request.include), exclude=excludes):
                if _excluded(source.path, request.include, excludes):
                    skipped.append(source.path)
                    continue
                if len(source.content.encode("utf-8", errors="ignore")) > self.config.max_file_bytes:
                    # A generated 5 MB bundle would otherwise dominate the
                    # index and answer every question with itself.
                    skipped.append(source.path)
                    continue

                batch.append(source)
                self._documents.add(f"{source.repository}:{source.path}")

                if len(batch) >= self.config.batch_size:
                    done_files, done_chunks = await flush(batch)
                    files_indexed += done_files
                    chunks_indexed += done_chunks
                    batch = []

            done_files, done_chunks = await flush(batch)
            files_indexed += done_files
            chunks_indexed += done_chunks
        except Exception as exc:
            await self.events.emit(
                EventType.INDEX_FAILED,
                repository=request.repository,
                error=str(exc),
            )
            if isinstance(exc, IndexError_):
                raise
            raise IndexError_("indexing failed", repository=request.repository, cause=str(exc)) from exc

        duration = time.monotonic() - started
        METRICS.indexing_seconds.observe(duration)
        METRICS.index_chunks.labels(index="lexical").set(self.lexical.size)
        METRICS.index_chunks.labels(index="semantic").set(self.semantic.size)
        METRICS.index_documents.set(len(self._documents))

        await self.events.emit(
            EventType.REPOSITORY_INDEXED,
            repository=request.repository,
            revision=request.revision,
            files=files_indexed,
            chunks=chunks_indexed,
            duration_seconds=round(duration, 4),
        )

        _logger.info(
            "indexed repository",
            extra={
                "repository": request.repository,
                "revision": request.revision,
                "files": files_indexed,
                "chunks": chunks_indexed,
                "skipped": len(skipped),
                "duration_seconds": round(duration, 4),
            },
        )

        return IndexResult(
            repository=request.repository,
            revision=request.revision,
            files_indexed=files_indexed,
            chunks_indexed=chunks_indexed,
            duration_seconds=round(duration, 4),
            skipped=tuple(skipped[:50]),
        )

    async def index_files(self, files: Sequence[SourceFile]) -> int:
        """Index an explicit set of files. Used by tests and the demo corpus."""
        chunks = await asyncio.to_thread(self._chunk_batch, tuple(files))
        for source in files:
            self._documents.add(f"{source.repository}:{source.path}")
        await self._store(chunks)
        METRICS.index_chunks.labels(index="lexical").set(self.lexical.size)
        METRICS.index_chunks.labels(index="semantic").set(self.semantic.size)
        METRICS.index_documents.set(len(self._documents))
        return len(chunks)

    def _chunk_batch(self, files: tuple[SourceFile, ...]) -> tuple[Chunk, ...]:
        """Runs on a worker thread — must not touch shared mutable state."""
        chunks: list[Chunk] = []
        for source in files:
            chunks.extend(self._chunker.chunk(source))
        return tuple(chunks)

    async def _store(self, chunks: tuple[Chunk, ...]) -> None:
        if not chunks:
            return
        # Durable store first. If persistence fails, the in-memory indexes stay
        # consistent with what actually survived a restart.
        await self.repository.upsert_many(chunks)
        self.lexical.add_all(chunks)
        # Embedding is the expensive step; hand the whole batch over at once so
        # NumPy sees one matrix rather than N vectors.
        await asyncio.to_thread(self.semantic.add_all, chunks)
        await self.events.emit(EventType.CHUNKS_INDEXED, count=len(chunks))

    def _clear_indexes(self, repository: str) -> None:
        for chunk in list(self.lexical.chunks()):
            if chunk.repository == repository:
                self.lexical.remove(chunk.id)
                self.semantic.remove(chunk.id)
        self._documents = {doc for doc in self._documents if not doc.startswith(f"{repository}:")}


def _excluded(path: str, includes: Sequence[str], excludes: Sequence[str]) -> bool:
    """Exclusions win over inclusions.

    The safer default: an accidental match on ``**/*`` should never drag
    ``node_modules`` back into the index.
    """
    # Directory check first, by path segment. Globbing cannot express "this
    # directory name at any depth including the root" without two patterns.
    if DEFAULT_EXCLUDED_DIRS.intersection(PurePosixPath(path).parts[:-1]):
        return True
    if any(fnmatch.fnmatch(path, pattern) for pattern in excludes):
        return True
    if includes and not any(fnmatch.fnmatch(path, pattern) for pattern in includes):
        return True
    return False
