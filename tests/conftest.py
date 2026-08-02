"""Shared fixtures.

Fixtures build real objects over the in-memory adapters rather than mocks. The
in-memory adapters are production code paths, so a test that passes against them
says something about production; a test that passes against a mock says only
that the mock was configured to make it pass.

Mocks appear in exactly one place — where the collaborator is the network.
"""

from __future__ import annotations

import asyncio
from typing import AsyncIterator

import pytest

from helioslite.adapters.memory import InMemoryCache, InMemoryChunkRepository
from helioslite.adapters.synthetic import DEMO_FILES, ScriptedModel, SyntheticRepositoryReader, eval_suite
from helioslite.app.bus import InProcessEventBus
from helioslite.app.dto import IndexRequest
from helioslite.app.indexing import IndexingConfig, IndexingService
from helioslite.app.service import KnowledgeService
from helioslite.app.tools_builtin import ToolContext, build_registry
from helioslite.config.settings import Settings
from helioslite.container import Container, build_container
from helioslite.domain.analyzer import Analyzer
from helioslite.domain.chunking import Chunker, ChunkingPolicy
from helioslite.domain.documents import SourceFile
from helioslite.domain.lexical import BM25Index
from helioslite.domain.pipeline import HybridRetriever, RetrievalConfig
from helioslite.domain.vectors import HashingEmbedder, VectorIndex


@pytest.fixture
def settings() -> Settings:
    """Deterministic settings that never touch the network."""
    return Settings(
        environment="test",
        log_level="WARNING",
        model_provider="",
        database_url="",
        redis_url="",
    )


@pytest.fixture
def files() -> tuple[SourceFile, ...]:
    return DEMO_FILES


@pytest.fixture
def chunker() -> Chunker:
    return Chunker(ChunkingPolicy())


@pytest.fixture
def chunks(chunker: Chunker, files: tuple[SourceFile, ...]):
    result = []
    for source in files:
        result.extend(chunker.chunk(source))
    return tuple(result)


@pytest.fixture
def analyzer() -> Analyzer:
    return Analyzer()


@pytest.fixture
def lexical(chunks, analyzer: Analyzer) -> BM25Index:
    index = BM25Index(analyzer=analyzer)
    index.add_all(chunks)
    return index


@pytest.fixture
def semantic(chunks, analyzer: Analyzer) -> VectorIndex:
    # 128 dimensions rather than the production 384: the tests assert on
    # ordering, not on absolute similarity, and a third of the arithmetic
    # keeps the suite fast.
    index = VectorIndex(embedder=HashingEmbedder(dimensions_=128, analyzer=analyzer))
    index.add_all(chunks)
    return index


@pytest.fixture
def retriever(lexical: BM25Index, semantic: VectorIndex) -> HybridRetriever:
    return HybridRetriever(
        lexical=lexical,
        semantic=semantic,
        config=RetrievalConfig(candidates_per_retriever=20, fusion_top_k=15, rerank_top_k=10, final_k=6),
    )


@pytest.fixture
def tool_context(retriever: HybridRetriever) -> ToolContext:
    return ToolContext(retriever=retriever)


@pytest.fixture
def registry():
    return build_registry()


@pytest.fixture
def events() -> InProcessEventBus:
    return InProcessEventBus()


@pytest.fixture
def repository() -> InMemoryChunkRepository:
    return InMemoryChunkRepository()


@pytest.fixture
def cache() -> InMemoryCache:
    return InMemoryCache()


@pytest.fixture
def indexing(repository, events) -> IndexingService:
    return IndexingService(
        lexical=BM25Index(),
        semantic=VectorIndex(embedder=HashingEmbedder(dimensions_=128)),
        repository=repository,
        events=events,
        config=IndexingConfig(workers=2, batch_size=8),
    )


@pytest.fixture
def reader() -> SyntheticRepositoryReader:
    return SyntheticRepositoryReader(files_=DEMO_FILES)


@pytest.fixture
async def service(indexing: IndexingService, events: InProcessEventBus, reader) -> AsyncIterator[KnowledgeService]:
    """A fully indexed service over the demo corpus."""
    await indexing.index(reader, IndexRequest(repository=reader.repository))
    retriever = HybridRetriever(
        lexical=indexing.lexical,
        semantic=indexing.semantic,
        config=RetrievalConfig(candidates_per_retriever=20, fusion_top_k=15, rerank_top_k=10, final_k=6),
    )
    yield KnowledgeService(
        retriever=retriever,
        indexing=indexing,
        model=ScriptedModel(),
        events=events,
    )
    await events.close()


@pytest.fixture
async def container(settings: Settings) -> AsyncIterator[Container]:
    built = build_container(settings)
    await built.warm_up()
    yield built
    await built.shutdown()


@pytest.fixture
def cases():
    return eval_suite()


class FakeClock:
    """A clock the test drives.

    Every timing-dependent policy in this codebase takes an injected clock so
    that expiry, backoff and breaker transitions can be tested exactly rather
    than approximately. A test that sleeps is slow *and* flaky.
    """

    def __init__(self, start: float = 0.0) -> None:
        self.value = start

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def instant_sleep():
    """A sleep that records instead of waiting."""
    calls: list[float] = []

    async def sleep(seconds: float) -> None:
        calls.append(seconds)
        await asyncio.sleep(0)

    sleep.calls = calls  # type: ignore[attr-defined]
    return sleep
