"""The agent's tool set.

Five tools, all read-only, all cheap, all returning content the model can cite.
The set is small on purpose: every additional tool widens the model's decision
space, and a model that must choose between fifteen near-synonymous tools picks
wrongly far more often than one choosing between five distinct ones.

Every tool that returns code returns it with **line numbers**, because a
citation to ``auth.py:40-58`` is only verifiable if the model saw those numbers.
Tools that return code also report their chunk ids, which is what lets the
grounding verifier check the answer against the exact bytes the model was shown
rather than against a re-retrieval that may differ.

Tool handlers receive a :class:`ToolContext` — the *only* place the agent loop
touches the retrieval stack.
"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass, field
from typing import Sequence

from ..domain.documents import Chunk
from ..domain.errors import RetrievalError, ToolError
from ..domain.pipeline import HybridRetriever
from ..domain.tools import Param, ParamType, ToolRegistry, ToolSpec, function_tool

__all__ = ["ToolContext", "build_registry", "SEARCH_CODE", "READ_FILE", "FIND_SYMBOL", "LIST_FILES", "GREP"]

MAX_LINES_PER_READ = 200
MAX_GREP_HITS = 40


@dataclass(slots=True)
class ToolContext:
    """What the tools are allowed to reach.

    Everything the agent can touch passes through this object, which makes the
    blast radius of a tool call auditable: there is no ambient filesystem
    access, no network, and no way for a tool to reach code that was not
    indexed.
    """

    retriever: HybridRetriever
    #: Accumulated across the run so the grounding verifier can check the
    #: answer against exactly what the model was shown.
    seen: dict[str, Chunk] = field(default_factory=dict)
    repository: str = "local"

    def remember(self, chunks: Sequence[Chunk]) -> None:
        for chunk in chunks:
            self.seen[chunk.id] = chunk

    def resolve_chunks(self, chunk_ids: Sequence[str]) -> tuple[Chunk, ...]:
        return tuple(self.seen[cid] for cid in chunk_ids if cid in self.seen)

    def all_chunks(self) -> tuple[Chunk, ...]:
        index = self.retriever.lexical
        return tuple(index.chunks())

    def chunks_for_path(self, path: str) -> tuple[Chunk, ...]:
        return tuple(sorted((c for c in self.all_chunks() if c.path == path), key=lambda c: c.span.start_line))


def _numbered(chunk: Chunk) -> str:
    """Render a chunk with absolute line numbers.

    Absolute, not relative to the chunk: a model shown ``1:`` for what is
    actually line 412 will cite line 1, and the citation will be wrong in a way
    that looks right.
    """
    lines = chunk.content.splitlines()
    start = chunk.span.start_line
    width = len(str(start + len(lines)))
    body = "\n".join(f"{start + offset:>{width}}| {line}" for offset, line in enumerate(lines))
    return f"{chunk.path}:{chunk.span.start_line}-{chunk.span.end_line}\n{body}"


# --------------------------------------------------------------------------
# search_code
# --------------------------------------------------------------------------

SEARCH_CODE = ToolSpec(
    name="search_code",
    description=(
        "Search the indexed repository for code relevant to a natural-language question "
        "or a set of keywords. Returns ranked snippets with file paths and line numbers. "
        "Use this first for any question about behaviour, and prefer several specific "
        "queries over one broad one."
    ),
    params=(
        Param("query", ParamType.STRING, "What to look for. Natural language or keywords."),
        Param("k", ParamType.INTEGER, "How many snippets to return.", required=False, default=6, minimum=1, maximum=20),
    ),
    timeout_seconds=8.0,
)


async def _search_code(query: str, context: ToolContext, k: int = 6) -> tuple[str, tuple[str, ...]]:
    try:
        outcome = context.retriever.retrieve(str(query), k=int(k))
    except RetrievalError as exc:
        raise ToolError("search failed", reason=str(exc)) from exc

    chunks = outcome.chunks
    if not chunks:
        # An explicit "nothing found" is far more useful to the model than an
        # empty string, which it tends to read as a malfunction and retry.
        return "No matching code found. Try different keywords or a symbol name.", ()

    context.remember(chunks)
    rendered = "\n\n".join(_numbered(chunk) for chunk in chunks)
    return rendered, tuple(chunk.id for chunk in chunks)


# --------------------------------------------------------------------------
# read_file
# --------------------------------------------------------------------------

READ_FILE = ToolSpec(
    name="read_file",
    description=(
        "Read a numbered line range from an indexed file. Use after search_code to see "
        "the surrounding context of a promising snippet before citing it."
    ),
    params=(
        Param("path", ParamType.STRING, "Repository-relative file path."),
        Param("start_line", ParamType.INTEGER, "First line, 1-indexed.", required=False, default=1, minimum=1),
        Param(
            "end_line",
            ParamType.INTEGER,
            f"Last line, inclusive. At most {MAX_LINES_PER_READ} lines per call.",
            required=False,
            default=0,
            minimum=0,
        ),
    ),
    timeout_seconds=5.0,
)


async def _read_file(
    path: str, context: ToolContext, start_line: int = 1, end_line: int = 0
) -> tuple[str, tuple[str, ...]]:
    path = str(path).strip()
    start = max(1, int(start_line))
    requested_end = int(end_line)

    chunks = context.chunks_for_path(path)
    if not chunks:
        available = sorted({c.path for c in context.all_chunks() if path.split("/")[-1] in c.path})[:5]
        hint = f" Did you mean: {', '.join(available)}?" if available else ""
        raise ToolError(f"'{path}' is not in the index.{hint}", path=path)

    end = requested_end if requested_end > 0 else start + MAX_LINES_PER_READ - 1
    end = min(end, start + MAX_LINES_PER_READ - 1)

    selected = [c for c in chunks if c.span.start_line <= end and c.span.end_line >= start]
    if not selected:
        span = f"{chunks[0].span.start_line}-{chunks[-1].span.end_line}"
        raise ToolError(f"lines {start}-{end} are outside '{path}' (indexed range {span})", path=path)

    context.remember(selected)
    return "\n\n".join(_numbered(chunk) for chunk in selected), tuple(c.id for c in selected)


# --------------------------------------------------------------------------
# find_symbol
# --------------------------------------------------------------------------

FIND_SYMBOL = ToolSpec(
    name="find_symbol",
    description=(
        "Find where a function, class, struct or type is defined. Exact or prefix match on "
        "the symbol name. Faster and more precise than search_code when you already know the name."
    ),
    params=(
        Param("symbol", ParamType.STRING, "The identifier to locate."),
        Param(
            "k", ParamType.INTEGER, "Maximum definitions to return.", required=False, default=5, minimum=1, maximum=20
        ),
    ),
    timeout_seconds=5.0,
)


async def _find_symbol(symbol: str, context: ToolContext, k: int = 5) -> tuple[str, tuple[str, ...]]:
    symbol = str(symbol).strip()
    k = int(k)
    if not symbol:
        raise ToolError("symbol must not be empty")

    lowered = symbol.lower()
    exact: list[Chunk] = []
    partial: list[Chunk] = []
    for chunk in context.all_chunks():
        if not chunk.symbol:
            continue
        name = chunk.symbol.lower()
        if name == lowered:
            exact.append(chunk)
        elif lowered in name:
            partial.append(chunk)

    # Exact before partial, so `User` does not bury itself under `UserRepository`.
    found = (exact + partial)[:k]
    if not found:
        return f"No definition of '{symbol}' found in the index. Try search_code instead.", ()

    context.remember(found)
    return "\n\n".join(_numbered(chunk) for chunk in found), tuple(c.id for c in found)


# --------------------------------------------------------------------------
# list_files
# --------------------------------------------------------------------------

LIST_FILES = ToolSpec(
    name="list_files",
    description=(
        "List indexed file paths, optionally filtered by a glob such as 'src/**/*.py'. "
        "Use to orient yourself when you do not yet know the repository layout."
    ),
    params=(
        Param("pattern", ParamType.STRING, "Glob pattern.", required=False, default="*"),
        Param("limit", ParamType.INTEGER, "Maximum paths.", required=False, default=50, minimum=1, maximum=300),
    ),
    timeout_seconds=5.0,
)


async def _list_files(context: ToolContext, pattern: str = "*", limit: int = 50) -> str:
    pattern = str(pattern or "*")
    limit = int(limit)
    paths = sorted({chunk.path for chunk in context.all_chunks()})
    matched = [p for p in paths if fnmatch.fnmatch(p, pattern)] if pattern != "*" else paths
    if not matched:
        return f"No indexed files match '{pattern}'. {len(paths)} files are indexed."
    shown = matched[:limit]
    suffix = f"\n… {len(matched) - len(shown)} more" if len(matched) > len(shown) else ""
    return "\n".join(shown) + suffix


# --------------------------------------------------------------------------
# grep
# --------------------------------------------------------------------------

GREP = ToolSpec(
    name="grep",
    description=(
        "Literal or regular-expression search across indexed file contents. Returns matching "
        "lines with their line numbers. Use for exact strings — error messages, config keys, "
        "env var names — where semantic search is imprecise."
    ),
    params=(
        Param("pattern", ParamType.STRING, "Literal text or a regular expression."),
        Param("regex", ParamType.BOOLEAN, "Treat the pattern as a regex.", required=False, default=False),
        Param("path_glob", ParamType.STRING, "Restrict to matching paths.", required=False, default=""),
        Param(
            "limit",
            ParamType.INTEGER,
            "Maximum matching lines.",
            required=False,
            default=20,
            minimum=1,
            maximum=MAX_GREP_HITS,
        ),
    ),
    timeout_seconds=8.0,
)


async def _grep(
    pattern: str,
    context: ToolContext,
    regex: bool = False,
    path_glob: str = "",
    limit: int = 20,
) -> tuple[str, tuple[str, ...]]:
    raw = str(pattern)
    use_regex = bool(regex)
    path_glob = str(path_glob or "")
    limit = min(int(limit), MAX_GREP_HITS)

    try:
        # A model-authored regex is untrusted input: a bad one must surface as a
        # tool error the agent can recover from, not as a 500.
        matcher = re.compile(raw if use_regex else re.escape(raw), re.IGNORECASE)
    except re.error as exc:
        raise ToolError(f"invalid regular expression: {exc}", pattern=raw) from exc

    hits: list[str] = []
    matched_ids: list[str] = []
    for chunk in context.all_chunks():
        if path_glob and not fnmatch.fnmatch(chunk.path, path_glob):
            continue
        for offset, line in enumerate(chunk.content.splitlines()):
            if matcher.search(line):
                hits.append(f"{chunk.path}:{chunk.span.start_line + offset}| {line.strip()[:200]}")
                matched_ids.append(chunk.id)
                if len(hits) >= limit:
                    break
        if len(hits) >= limit:
            break

    if not hits:
        return f"No lines match '{raw}'.", ()

    context.remember([c for c in context.all_chunks() if c.id in set(matched_ids)])
    return "\n".join(hits), tuple(dict.fromkeys(matched_ids))


def build_registry() -> ToolRegistry:
    """Assemble the default tool set.

    A factory rather than a module-level singleton so each agent run can hold
    its own registry — sharing one across concurrent requests would share the
    contexts bound into it.
    """
    registry = ToolRegistry()
    registry.register_all(
        (
            function_tool(SEARCH_CODE, _search_code),
            function_tool(READ_FILE, _read_file),
            function_tool(FIND_SYMBOL, _find_symbol),
            function_tool(LIST_FILES, _list_files),
            function_tool(GREP, _grep),
        )
    )
    return registry
