"""Core value objects: source files, chunks, citations and retrieval results.

Everything here is frozen. A retrieval pipeline that mutates its inputs is
impossible to reason about once fusion and reranking start sharing candidate
objects between ranked lists — and they do.

The single most important type is :class:`Citation`. A claim without one is,
for this system's purposes, not an answer.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Iterable, Iterator, Self

from .errors import ValidationError

__all__ = [
    "Language",
    "SourceFile",
    "Span",
    "Chunk",
    "Citation",
    "ScoredChunk",
    "RankedList",
    "detect_language",
    "chunk_id",
]


class Language(StrEnum):
    """Languages the chunker knows structural rules for.

    ``UNKNOWN`` is a first-class member rather than ``None`` so that every code
    path handling a language handles the unrecognised case explicitly — a
    nullable enum invites the one ``if lang:`` that skips it.
    """

    PYTHON = "python"
    RUST = "rust"
    TYPESCRIPT = "typescript"
    JAVASCRIPT = "javascript"
    GO = "go"
    JAVA = "java"
    MARKDOWN = "markdown"
    YAML = "yaml"
    JSON = "json"
    SQL = "sql"
    UNKNOWN = "unknown"


_EXTENSIONS: dict[str, Language] = {
    ".py": Language.PYTHON,
    ".pyi": Language.PYTHON,
    ".rs": Language.RUST,
    ".ts": Language.TYPESCRIPT,
    ".tsx": Language.TYPESCRIPT,
    ".js": Language.JAVASCRIPT,
    ".jsx": Language.JAVASCRIPT,
    ".mjs": Language.JAVASCRIPT,
    ".go": Language.GO,
    ".java": Language.JAVA,
    ".md": Language.MARKDOWN,
    ".markdown": Language.MARKDOWN,
    ".yml": Language.YAML,
    ".yaml": Language.YAML,
    ".json": Language.JSON,
    ".sql": Language.SQL,
}


def detect_language(path: str) -> Language:
    """Infer a language from a path suffix.

    Extension-based and nothing more. Content sniffing would be more accurate
    on the handful of extensionless files in a repository and considerably less
    predictable on the thousands that have one; the chunker degrades gracefully
    for ``UNKNOWN`` anyway.
    """
    lowered = path.lower()
    # Longest suffix wins, so ``.d.ts`` cannot be misread by a shorter rule
    # added later.
    for suffix in sorted(_EXTENSIONS, key=len, reverse=True):
        if lowered.endswith(suffix):
            return _EXTENSIONS[suffix]
    return Language.UNKNOWN


@dataclass(frozen=True, slots=True)
class SourceFile:
    """A single file of a repository at a known revision.

    ``revision`` is part of identity. The same path at two commits is two
    different files, and conflating them is how a citation ends up pointing at
    a line that has since moved.
    """

    path: str
    content: str
    revision: str = "HEAD"
    repository: str = "local"

    def __post_init__(self) -> None:
        if not self.path:
            raise ValidationError("source file path must not be empty")
        if "\x00" in self.content:
            # Binary content in a text pipeline produces garbage embeddings and
            # unreadable citations. Reject it at the boundary.
            raise ValidationError("source file content must be text", path=self.path)

    @property
    def language(self) -> Language:
        return detect_language(self.path)

    @property
    def lines(self) -> tuple[str, ...]:
        """1-indexed externally; this tuple is 0-indexed. See :meth:`slice`."""
        return tuple(self.content.splitlines())

    @property
    def line_count(self) -> int:
        return len(self.lines)

    def slice(self, start_line: int, end_line: int) -> str:
        """Return lines ``start_line..end_line`` inclusive, 1-indexed.

        1-indexed because that is what editors, stack traces, ``git blame`` and
        every human reading a citation use. Converting once here is cheaper
        than converting in every reader's head.
        """
        if start_line < 1 or end_line < start_line:
            raise ValidationError(
                "invalid line range",
                path=self.path,
                start_line=start_line,
                end_line=end_line,
            )
        return "\n".join(self.lines[start_line - 1 : end_line])


@dataclass(frozen=True, slots=True, order=True)
class Span:
    """An inclusive, 1-indexed line range."""

    start_line: int
    end_line: int

    def __post_init__(self) -> None:
        if self.start_line < 1:
            raise ValidationError("spans are 1-indexed", start_line=self.start_line)
        if self.end_line < self.start_line:
            raise ValidationError(
                "span end precedes start",
                start_line=self.start_line,
                end_line=self.end_line,
            )

    @property
    def length(self) -> int:
        return self.end_line - self.start_line + 1

    def overlaps(self, other: Span) -> bool:
        return self.start_line <= other.end_line and other.start_line <= self.end_line

    def merge(self, other: Span) -> Span:
        """Smallest span containing both. Used to coalesce adjacent citations."""
        return Span(min(self.start_line, other.start_line), max(self.end_line, other.end_line))


def chunk_id(repository: str, revision: str, path: str, span: Span) -> str:
    """A deterministic, content-independent identity for a chunk.

    Deterministic so that re-indexing the same revision produces the same ids
    and an incremental update can diff old against new. Content-independent so
    that a whitespace-only edit does not orphan every downstream reference —
    content changes are tracked by :attr:`Chunk.content_hash` instead.
    """
    digest = hashlib.sha256(
        f"{repository}\x1f{revision}\x1f{path}\x1f{span.start_line}\x1f{span.end_line}".encode()
    ).hexdigest()
    return digest[:32]


@dataclass(frozen=True, slots=True)
class Chunk:
    """A retrievable unit of code with the provenance needed to cite it.

    A chunk is not "some text". It is *text plus the coordinates that let a
    reader verify it*, which is why ``path``, ``span`` and ``revision`` are not
    optional metadata but part of the type.
    """

    id: str
    repository: str
    revision: str
    path: str
    span: Span
    content: str
    language: Language = Language.UNKNOWN
    #: Enclosing symbol (function, class, heading) when the chunker could
    #: determine one. Used for reranking and for readable citation labels.
    symbol: str | None = None
    #: Free-form tags, e.g. ``("test",)`` or ``("generated",)``.
    tags: tuple[str, ...] = ()

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.content.encode()).hexdigest()[:16]

    @property
    def label(self) -> str:
        """How this chunk is named to a human, and to the model."""
        where = f"{self.path}:{self.span.start_line}-{self.span.end_line}"
        return f"{self.symbol} ({where})" if self.symbol else where

    def with_tags(self, *tags: str) -> Self:
        return replace(self, tags=tuple(dict.fromkeys((*self.tags, *tags))))


@dataclass(frozen=True, slots=True)
class Citation:
    """A pointer from a claim back to the exact lines that support it."""

    repository: str
    revision: str
    path: str
    span: Span
    #: The verbatim supporting text, captured at answer time. Stored rather
    #: than re-read so that a citation remains checkable even if the working
    #: tree has moved on.
    quote: str
    chunk_id: str | None = None

    @property
    def locator(self) -> str:
        return f"{self.path}:{self.span.start_line}-{self.span.end_line}"

    @classmethod
    def from_chunk(cls, chunk: Chunk, quote: str | None = None) -> Citation:
        return cls(
            repository=chunk.repository,
            revision=chunk.revision,
            path=chunk.path,
            span=chunk.span,
            quote=quote if quote is not None else chunk.content,
            chunk_id=chunk.id,
        )

    def merged_with(self, other: Citation) -> Citation:
        """Coalesce two citations into the same file.

        Three citations to lines 10-12, 13-15 and 16-18 of one file are noise;
        one citation to 10-18 is information.
        """
        if (self.repository, self.revision, self.path) != (other.repository, other.revision, other.path):
            raise ValidationError("cannot merge citations from different files")
        span = self.span.merge(other.span)
        longer = self.quote if len(self.quote) >= len(other.quote) else other.quote
        return replace(self, span=span, quote=longer)


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    """A chunk with a score and the name of whatever produced it.

    ``source`` is carried through fusion and reranking so that a bad answer can
    be traced to the retriever that surfaced the bad evidence. Without it,
    debugging a hybrid pipeline is guesswork.
    """

    chunk: Chunk
    score: float
    source: str = "unknown"
    #: Per-stage scores accumulated along the pipeline, e.g.
    #: ``{"bm25": 8.1, "vector": 0.62, "rrf": 0.031, "rerank": 0.88}``.
    components: tuple[tuple[str, float], ...] = ()

    def with_score(self, score: float, *, source: str, component: str | None = None) -> ScoredChunk:
        components = self.components
        if component is not None:
            components = (*components, (component, score))
        return ScoredChunk(chunk=self.chunk, score=score, source=source, components=components)


@dataclass(frozen=True, slots=True)
class RankedList:
    """An ordered retrieval result, sorted by descending score.

    A tiny wrapper rather than a bare list, because "is this sorted?" and "is
    this deduplicated?" are questions every fusion implementation gets wrong at
    least once. Here the invariant is established at construction.
    """

    retriever: str
    items: tuple[ScoredChunk, ...] = field(default=())

    @classmethod
    def of(cls, retriever: str, items: Iterable[ScoredChunk]) -> RankedList:
        # Stable sort on a deterministic secondary key: two chunks with equal
        # scores must not swap places between runs, or the evaluation harness
        # reports phantom regressions.
        ordered = sorted(items, key=lambda s: (-s.score, s.chunk.id))
        return cls(retriever=retriever, items=tuple(ordered))

    def __iter__(self) -> Iterator[ScoredChunk]:
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def top(self, k: int) -> RankedList:
        if k < 0:
            raise ValidationError("k must not be negative", k=k)
        return RankedList(retriever=self.retriever, items=self.items[:k])

    def ids(self) -> tuple[str, ...]:
        return tuple(item.chunk.id for item in self.items)

    def rank_of(self, chunk_id_: str) -> int | None:
        """1-indexed rank, or ``None`` if absent. Used by MRR."""
        for index, item in enumerate(self.items, start=1):
            if item.chunk.id == chunk_id_:
                return index
        return None


_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def identifiers(text: str) -> list[str]:
    """Extract identifier-like tokens. Shared by the chunker and the analyzer."""
    return _IDENTIFIER.findall(text)
