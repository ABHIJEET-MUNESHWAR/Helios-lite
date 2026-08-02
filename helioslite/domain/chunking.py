"""Chunking source files into retrievable, citable units.

The whole system's citation quality is decided here. Retrieval can only cite
what chunking produced, so a chunk that straddles two unrelated functions
guarantees a citation that points at partly irrelevant lines, no matter how
good the embedding model is.

Three rules, in priority order:

1. **Never split mid-construct when a construct is detectable.** A function
   body torn in half retrieves badly and cites worse.
2. **Keep chunks small enough to be read.** A 400-line citation is not
   evidence, it is a homework assignment.
3. **Overlap adjacent chunks slightly.** A definition on the last line of one
   chunk and its use on the first line of the next would otherwise be
   unretrievable together.

This is a structural chunker driven by indentation and language-specific
declaration patterns, not a parser. A real tree-sitter grammar would be more
accurate; it would also be a compiled dependency per language. The trade is
documented in EVALUATION.md.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .documents import Chunk, Language, SourceFile, Span, chunk_id
from .errors import ValidationError

__all__ = ["ChunkingPolicy", "Chunker", "chunk_file", "chunk_files"]


# Patterns that mark the start of a top-level construct worth chunking around.
# Deliberately anchored to column zero or a single indent level: a `def` nested
# four levels deep is an implementation detail of its parent, not a peer.
_DECLARATIONS: dict[Language, re.Pattern[str]] = {
    Language.PYTHON: re.compile(r"^(?:@\w|(?:async\s+)?def\s|class\s)"),
    Language.RUST: re.compile(r"^(?:pub\s+)?(?:async\s+)?(?:fn|struct|enum|trait|impl|mod)\s"),
    Language.TYPESCRIPT: re.compile(
        r"^(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function|class|interface|type|const|enum)\s"
    ),
    Language.JAVASCRIPT: re.compile(r"^(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function|class|const)\s"),
    Language.GO: re.compile(r"^(?:func|type|var|const)\s"),
    Language.JAVA: re.compile(r"^\s*(?:public|private|protected|static|final|abstract|class|interface|enum)\s"),
    Language.SQL: re.compile(r"^(?:CREATE|ALTER|DROP|INSERT|SELECT|WITH)\s", re.IGNORECASE),
    Language.MARKDOWN: re.compile(r"^#{1,6}\s"),
}

# Extracts a readable symbol name from a declaration line.
_SYMBOL = re.compile(
    r"(?:def|class|fn|func|struct|enum|trait|impl|mod|function|interface|type|const|var)\s+([A-Za-z_][A-Za-z0-9_]*)"
)
_MARKDOWN_HEADING = re.compile(r"^#{1,6}\s+(.*?)\s*$")


@dataclass(frozen=True, slots=True)
class ChunkingPolicy:
    """Tunable limits, validated once at construction.

    Defaults were chosen against a mixed Python/Rust/TypeScript corpus: 60
    lines is roughly the point past which a reader stops reading a citation,
    and 8 lines of overlap covers the common "signature here, body there" case
    without meaningfully inflating the index.
    """

    max_lines: int = 60
    min_lines: int = 3
    overlap_lines: int = 8
    #: Files longer than this are chunked but flagged; usually generated code
    #: or vendored dependencies, which pollute retrieval if ranked normally.
    large_file_lines: int = 2000

    def __post_init__(self) -> None:
        if self.max_lines < 1:
            raise ValidationError("max_lines must be positive", max_lines=self.max_lines)
        if self.min_lines < 1:
            raise ValidationError("min_lines must be positive", min_lines=self.min_lines)
        if self.min_lines > self.max_lines:
            raise ValidationError(
                "min_lines exceeds max_lines",
                min_lines=self.min_lines,
                max_lines=self.max_lines,
            )
        if self.overlap_lines < 0:
            raise ValidationError("overlap_lines must not be negative", overlap=self.overlap_lines)
        if self.overlap_lines >= self.max_lines:
            # Overlap at or above the window size makes the sliding window fail
            # to advance — an infinite loop that would only show up on a large
            # file in production.
            raise ValidationError(
                "overlap_lines must be smaller than max_lines",
                overlap=self.overlap_lines,
                max_lines=self.max_lines,
            )


def _symbol_for(line: str, language: Language) -> str | None:
    if language is Language.MARKDOWN:
        match = _MARKDOWN_HEADING.match(line)
        return match.group(1) if match else None
    match = _SYMBOL.search(line)
    return match.group(1) if match else None


def _boundaries(lines: tuple[str, ...], language: Language) -> list[int]:
    """0-indexed line numbers where a new construct begins.

    Always includes line 0, so a file with no recognisable declaration still
    yields one region covering the whole file rather than none.
    """
    pattern = _DECLARATIONS.get(language)
    starts = [0]
    if pattern is None:
        return starts

    for index, line in enumerate(lines):
        if index == 0:
            continue
        stripped = line.lstrip()
        if not stripped:
            continue
        indent = len(line) - len(stripped)
        # Column zero for most languages; Java's pattern already allows leading
        # whitespace because its members are always nested inside a class.
        if language is Language.JAVA:
            if indent <= 4 and pattern.match(line):
                starts.append(index)
        elif indent == 0 and pattern.match(stripped):
            starts.append(index)

    return starts


class Chunker:
    """Splits :class:`SourceFile` values into :class:`Chunk` values.

    Stateless and reusable; the policy is the only state, and it is frozen.
    """

    __slots__ = ("_policy",)

    def __init__(self, policy: ChunkingPolicy | None = None) -> None:
        self._policy = policy or ChunkingPolicy()

    @property
    def policy(self) -> ChunkingPolicy:
        return self._policy

    def chunk(self, file: SourceFile) -> tuple[Chunk, ...]:
        lines = file.lines
        if not lines or not file.content.strip():
            # An empty file is not an error and not a chunk. Emitting a chunk
            # for it would put an empty document in the index, which scores
            # oddly in BM25 and embeds to the zero vector.
            return ()

        language = file.language
        policy = self._policy
        tags: tuple[str, ...] = ()
        if len(lines) > policy.large_file_lines:
            tags = (*tags, "large-file")
        if _looks_generated(file):
            tags = (*tags, "generated")
        if _looks_like_test(file.path):
            tags = (*tags, "test")

        starts = _boundaries(lines, language)
        regions = list(zip(starts, [*starts[1:], len(lines)], strict=True))

        chunks: list[Chunk] = []
        for region_start, region_end in regions:
            symbol = _symbol_for(lines[region_start], language)
            chunks.extend(self._window(file, lines, region_start, region_end, symbol, language, tags))

        return tuple(chunks)

    def _window(
        self,
        file: SourceFile,
        lines: tuple[str, ...],
        region_start: int,
        region_end: int,
        symbol: str | None,
        language: Language,
        tags: tuple[str, ...],
    ) -> list[Chunk]:
        """Slide a window over one region, respecting the size limits."""
        policy = self._policy
        out: list[Chunk] = []
        cursor = region_start

        while cursor < region_end:
            end = min(cursor + policy.max_lines, region_end)
            # If the tail after this window would be shorter than min_lines,
            # absorb it rather than emitting a two-line orphan that retrieves
            # on nothing and cites nothing useful.
            if 0 < region_end - end < policy.min_lines:
                end = region_end

            body = "\n".join(lines[cursor:end])
            if body.strip():
                span = Span(cursor + 1, end)
                out.append(
                    Chunk(
                        id=chunk_id(file.repository, file.revision, file.path, span),
                        repository=file.repository,
                        revision=file.revision,
                        path=file.path,
                        span=span,
                        content=body,
                        language=language,
                        symbol=symbol,
                        tags=tags,
                    )
                )

            if end >= region_end:
                break
            # Step back by the overlap so a construct spanning the seam appears
            # whole in at least one chunk. Guaranteed to advance because the
            # policy rejects overlap >= max_lines.
            cursor = end - policy.overlap_lines

        return out


_GENERATED_MARKERS = (
    "@generated",
    "code generated by",
    "do not edit",
    "auto-generated",
    "autogenerated",
)


def _looks_generated(file: SourceFile) -> bool:
    """Heuristic: generated code should not outrank hand-written code.

    Checked against the first 20 lines only — the marker is a header by
    convention, and scanning a 50 000-line generated file to find out that it
    is generated defeats the purpose.
    """
    head = "\n".join(file.lines[:20]).lower()
    return any(marker in head for marker in _GENERATED_MARKERS)


def _looks_like_test(path: str) -> bool:
    lowered = path.lower()
    return (
        "/tests/" in lowered
        or "/test/" in lowered
        or lowered.startswith(("test/", "tests/"))
        or lowered.endswith(("_test.py", "_test.go", "_test.rs", ".test.ts", ".test.tsx", ".spec.ts"))
        or lowered.rsplit("/", 1)[-1].startswith("test_")
    )


def chunk_file(file: SourceFile, policy: ChunkingPolicy | None = None) -> tuple[Chunk, ...]:
    """Convenience wrapper for a single file."""
    return Chunker(policy).chunk(file)


def chunk_files(
    files: list[SourceFile] | tuple[SourceFile, ...], policy: ChunkingPolicy | None = None
) -> tuple[Chunk, ...]:
    """Chunk a corpus.

    Sequential on purpose: the work is CPU-bound and per-file, so the caller
    decides whether to parallelise (see :mod:`helioslite.app.indexing`, which
    fans this out across a process pool for large repositories).
    """
    chunker = Chunker(policy)
    out: list[Chunk] = []
    for file in files:
        out.extend(chunker.chunk(file))
    return tuple(out)
