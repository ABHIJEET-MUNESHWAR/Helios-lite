"""Retrieval benchmarks.

Measures every stage of the funnel across a growing corpus so the complexity
claims in the README are backed by numbers rather than by intuition. Growth
factors matter more than absolute times here: doubling the corpus should
roughly double BM25 search, and should *not* change chunking throughput.

Run with::

    PYTHONPATH=. python3 -m benchmarks.bench_retrieval
"""

from __future__ import annotations

import asyncio
import statistics
import time
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

from helioslite.adapters.memory import InMemoryChunkRepository
from helioslite.adapters.synthetic import DEMO_FILES, ScriptedModel
from helioslite.app.bus import NullEventPublisher
from helioslite.app.indexing import IndexingService
from helioslite.app.service import KnowledgeService
from helioslite.domain.chunking import Chunker, ChunkingPolicy
from helioslite.domain.documents import SourceFile
from helioslite.domain.fusion import reciprocal_rank_fusion
from helioslite.domain.lexical import BM25Index
from helioslite.domain.pipeline import HybridRetriever
from helioslite.domain.vectors import HashingEmbedder, VectorIndex

#: Small but not trivial. Each measurement is a median of repeated runs, which
#: is far more stable than a mean when a GC pause lands mid-sample.
REPEATS = 5
CORPUS_SCALES = (1, 2, 4, 8)
QUERIES = (
    "how long is a token valid",
    "rate limiting burst size",
    "cache eviction policy",
    "verify token signature",
)


@dataclass(frozen=True, slots=True)
class Measurement:
    name: str
    scale: int
    items: int
    seconds: float
    complexity: str

    @property
    def per_item_us(self) -> float:
        return (self.seconds / self.items) * 1_000_000 if self.items else 0.0


def _median_seconds(operation: Callable[[], object], repeats: int = REPEATS) -> float:
    """Median wall time of `operation`.

    Median rather than min: the minimum flatters the code by reporting the one
    run that dodged every cache miss and scheduler preemption, which is not the
    latency any user experiences.
    """
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        operation()
        samples.append(time.perf_counter() - started)
    return statistics.median(samples)


def _synthesise(scale: int) -> tuple[SourceFile, ...]:
    """Grow the demo corpus by cloning it under distinct paths.

    Cloning keeps the token distribution realistic — random text would make
    BM25's IDF term degenerate and the benchmark meaningless.
    """
    files: list[SourceFile] = []
    for copy in range(scale):
        for source in DEMO_FILES:
            files.append(
                SourceFile(
                    path=f"copy{copy}/{source.path}" if copy else source.path,
                    content=source.content,
                    repository="bench",
                    revision="HEAD",
                )
            )
    return tuple(files)


def _build(files: Sequence[SourceFile]) -> tuple[BM25Index, VectorIndex, HybridRetriever]:
    chunker = Chunker(policy=ChunkingPolicy())
    chunks = [chunk for source in files for chunk in chunker.chunk(source)]
    lexical = BM25Index()
    lexical.add_all(chunks)
    semantic = VectorIndex(embedder=HashingEmbedder(dimensions_=384))
    semantic.add_all(chunks)
    return lexical, semantic, HybridRetriever(lexical=lexical, semantic=semantic)


def measure_all() -> list[Measurement]:
    results: list[Measurement] = []

    for scale in CORPUS_SCALES:
        files = _synthesise(scale)
        chunker = Chunker(policy=ChunkingPolicy())
        total_lines = sum(source.content.count("\n") + 1 for source in files)

        results.append(
            Measurement(
                "chunking",
                scale,
                total_lines,
                _median_seconds(lambda: [chunker.chunk(f) for f in files]),
                "O(L)",
            )
        )

        chunks = [chunk for source in files for chunk in chunker.chunk(source)]
        n = len(chunks)

        results.append(
            Measurement(
                "bm25_index_build",
                scale,
                n,
                _median_seconds(lambda: _fresh_bm25(chunks)),
                "O(N·t)",
            )
        )
        results.append(
            Measurement(
                "embed_corpus",
                scale,
                n,
                _median_seconds(lambda: _fresh_vectors(chunks)),
                "O(N·t·d)",
            )
        )

        lexical, semantic, retriever = _build(files)

        results.append(
            Measurement(
                "bm25_search",
                scale,
                n,
                _median_seconds(lambda: [lexical.search(q, k=60) for q in QUERIES]) / len(QUERIES),
                "O(q·postings)",
            )
        )
        results.append(
            Measurement(
                "vector_search",
                scale,
                n,
                _median_seconds(lambda: [semantic.search(q, k=60) for q in QUERIES]) / len(QUERIES),
                "O(N·d)",
            )
        )

        lex_hits = lexical.search(QUERIES[0], k=60)
        vec_hits = semantic.search(QUERIES[0], k=60)
        results.append(
            Measurement(
                "fusion_rrf",
                scale,
                len(lex_hits) + len(vec_hits),
                _median_seconds(lambda: reciprocal_rank_fusion((lex_hits, vec_hits), k=40)),
                "O(C log C)",
            )
        )

        results.append(
            Measurement(
                "retrieve_end_to_end",
                scale,
                n,
                _median_seconds(lambda: [retriever.retrieve(q, k=8) for q in QUERIES]) / len(QUERIES),
                "O(N·d)",
            )
        )

        results.append(
            Measurement(
                "ask_end_to_end",
                scale,
                n,
                _median_seconds(lambda: asyncio.run(_ask(files)), repeats=3) / len(QUERIES),
                "O(steps·N·d)",
            )
        )

    return results


def _fresh_bm25(chunks) -> BM25Index:
    index = BM25Index()
    index.add_all(chunks)
    return index


def _fresh_vectors(chunks) -> VectorIndex:
    index = VectorIndex(embedder=HashingEmbedder(dimensions_=384))
    index.add_all(chunks)
    return index


async def _ask(files: Sequence[SourceFile]) -> None:
    lexical, semantic, retriever = _build(files)
    service = KnowledgeService(
        retriever=retriever,
        indexing=IndexingService(
            lexical=lexical,
            semantic=semantic,
            repository=InMemoryChunkRepository(),
            events=NullEventPublisher(),
        ),
        model=ScriptedModel(),
        events=NullEventPublisher(),
    )
    for query in QUERIES:
        await service.ask(query)


def _growth(rows: Iterable[Measurement]) -> str:
    """Ratio of the largest scale to the smallest.

    This is the number that actually tests a complexity claim: a linear stage
    should grow with the corpus, a per-item constant one should not.
    """
    ordered = sorted(rows, key=lambda m: m.scale)
    if len(ordered) < 2 or ordered[0].seconds == 0:
        return "n/a"
    return f"{ordered[-1].seconds / ordered[0].seconds:.1f}x"


def main() -> None:
    results = measure_all()
    names = list(dict.fromkeys(m.name for m in results))

    print(f"\nHeliosLite retrieval benchmarks — median of {REPEATS} runs\n")
    header = f"{'stage':<22}{'complexity':<16}" + "".join(f"{'x' + str(s):>12}" for s in CORPUS_SCALES)
    print(header + f"{'growth':>10}")
    print("-" * len(header + f"{'growth':>10}"))

    for name in names:
        rows = [m for m in results if m.name == name]
        cells = "".join(f"{r.seconds * 1000:>11.3f}m" for r in sorted(rows, key=lambda m: m.scale))
        print(f"{name:<22}{rows[0].complexity:<16}{cells}{_growth(rows):>10}")

    print("\nper-item cost at the largest corpus")
    print("-" * 52)
    for name in names:
        largest = max((m for m in results if m.name == name), key=lambda m: m.scale)
        print(f"{name:<22}{largest.items:>8} items{largest.per_item_us:>12.2f} us/item")
    print()


if __name__ == "__main__":
    main()
