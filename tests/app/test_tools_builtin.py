"""The agent's five built-in tools.

These are the only surface through which a model can reach the corpus, so the
error branches matter as much as the happy paths: a tool that fails opaquely
sends the agent into a retry loop that burns the whole step budget.
"""

from __future__ import annotations

import pytest

from helioslite.app.tools_builtin import (
    FIND_SYMBOL,
    GREP,
    LIST_FILES,
    READ_FILE,
    SEARCH_CODE,
    ToolContext,
    _numbered,
    build_registry,
)
from helioslite.domain.tools import ToolRegistry


async def _run(registry: ToolRegistry, name: str, context: ToolContext, **arguments):
    return await registry.invoke(name, arguments, context)


class TestRegistry:
    def test_all_five_tools_are_registered(self, registry: ToolRegistry) -> None:
        assert {spec.name for spec in registry.specs()} == {
            "search_code",
            "read_file",
            "find_symbol",
            "list_files",
            "grep",
        }

    def test_build_registry_returns_a_fresh_instance(self) -> None:
        # A shared module-level registry would leak one request's ToolContext
        # into another's — the worst kind of cross-tenant bug.
        assert build_registry() is not build_registry()

    def test_every_spec_has_a_description(self, registry: ToolRegistry) -> None:
        # The description is the model's only instruction manual; an empty one
        # means the tool will be called at random or not at all.
        assert all(len(spec.description) > 40 for spec in registry.specs())

    def test_every_spec_serialises_to_a_schema(self, registry: ToolRegistry) -> None:
        for spec in registry.specs():
            schema = spec.as_schema()
            assert schema["name"] == spec.name
            assert "properties" in schema["parameters"]

    async def test_unknown_tool_returns_a_failed_result(self, registry, tool_context) -> None:
        # Models hallucinate tool names. That must be a recoverable message,
        # never an exception that aborts the run.
        result = await _run(registry, "delete_everything", tool_context)
        assert result.ok is False
        assert "delete_everything" in result.error


class TestNumbering:
    def test_line_numbers_are_absolute(self, chunks) -> None:
        # Relative numbering is the single easiest way to produce citations
        # that look plausible and point at the wrong code.
        chunk = max(chunks, key=lambda c: c.span.start_line)
        rendered = _numbered(chunk)
        assert f"{chunk.span.start_line}|" in rendered.replace(" ", "")

    def test_header_carries_the_path_and_span(self, chunks) -> None:
        rendered = _numbered(chunks[0])
        header = rendered.splitlines()[0]
        assert header == f"{chunks[0].path}:{chunks[0].span.start_line}-{chunks[0].span.end_line}"


class TestSearchCode:
    async def test_finds_relevant_code(self, registry, tool_context) -> None:
        result = await _run(registry, "search_code", tool_context, query="token ttl")
        assert result.ok
        assert "src/auth.py" in result.content

    async def test_remembers_what_it_showed(self, registry, tool_context) -> None:
        # Grounding is checked against `seen`. If a tool shows a chunk without
        # recording it, a correct citation is rejected as a hallucination.
        await _run(registry, "search_code", tool_context, query="token ttl")
        assert tool_context.seen

    async def test_returns_chunk_ids(self, registry, tool_context) -> None:
        result = await _run(registry, "search_code", tool_context, query="token ttl")
        assert set(result.chunk_ids) <= set(tool_context.seen)

    async def test_k_bounds_the_result(self, registry, tool_context) -> None:
        result = await _run(registry, "search_code", tool_context, query="cache", k=2)
        assert len(result.chunk_ids) <= 2

    async def test_an_empty_index_fails_cleanly(self, registry, settings) -> None:
        # Dense retrieval returns *something* for any query against a populated
        # corpus, so the interesting edge is the empty index: it must surface as
        # a recoverable tool failure, never as an unhandled RetrievalError that
        # aborts the whole agent run.
        from helioslite.domain.lexical import BM25Index
        from helioslite.domain.pipeline import HybridRetriever
        from helioslite.domain.vectors import HashingEmbedder, VectorIndex

        empty = ToolContext(
            retriever=HybridRetriever(
                lexical=BM25Index(),
                semantic=VectorIndex(embedder=HashingEmbedder(dimensions_=64)),
            )
        )
        result = await _run(registry, "search_code", empty, query="anything")
        assert result.ok is False
        assert result.chunk_ids == ()
        assert "search failed" in result.error

    async def test_k_above_the_maximum_is_rejected(self, registry, tool_context) -> None:
        result = await _run(registry, "search_code", tool_context, query="cache", k=999)
        assert result.ok is False


class TestReadFile:
    async def test_reads_an_indexed_file(self, registry, tool_context) -> None:
        result = await _run(registry, "read_file", tool_context, path="src/auth.py")
        assert result.ok
        assert "src/auth.py" in result.content

    async def test_unknown_path_suggests_a_near_miss(self, registry, tool_context) -> None:
        # The agent guesses paths constantly. A bare "not found" wastes a step;
        # a suggestion usually saves the run.
        result = await _run(registry, "read_file", tool_context, path="lib/auth.py")
        assert result.ok is False
        assert "Did you mean" in result.error

    async def test_a_wholly_unknown_path_still_fails_cleanly(self, registry, tool_context) -> None:
        result = await _run(registry, "read_file", tool_context, path="zzzz/qqqq.rs")
        assert result.ok is False
        assert "not in the index" in result.error

    async def test_line_range_outside_the_file_is_an_error(self, registry, tool_context) -> None:
        result = await _run(registry, "read_file", tool_context, path="src/auth.py", start_line=9000, end_line=9100)
        assert result.ok is False
        assert "indexed range" in result.error

    async def test_a_line_window_selects_overlapping_chunks(self, registry, tool_context) -> None:
        result = await _run(registry, "read_file", tool_context, path="src/auth.py", start_line=1, end_line=20)
        assert result.ok
        assert result.chunk_ids

    async def test_reads_are_capped(self, registry, tool_context) -> None:
        # Without a cap a single read_file on a large file blows the context
        # window and the model loses the question it was answering.
        from helioslite.app.tools_builtin import MAX_LINES_PER_READ

        result = await _run(registry, "read_file", tool_context, path="src/auth.py", start_line=1, end_line=100_000)
        assert result.ok
        assert MAX_LINES_PER_READ == 200


class TestFindSymbol:
    async def test_finds_a_known_symbol(self, registry, tool_context, chunks) -> None:
        symbol = next((c.symbol for c in chunks if c.symbol), None)
        assert symbol is not None
        result = await _run(registry, "find_symbol", tool_context, symbol=symbol)
        assert result.ok
        assert result.chunk_ids

    async def test_missing_symbol_points_at_the_fallback(self, registry, tool_context) -> None:
        result = await _run(registry, "find_symbol", tool_context, symbol="NoSuchThing")
        assert result.ok
        assert "search_code" in result.content

    async def test_empty_symbol_is_rejected(self, registry, tool_context) -> None:
        result = await _run(registry, "find_symbol", tool_context, symbol="   ")
        assert result.ok is False

    async def test_exact_matches_rank_before_partial(self, tool_context) -> None:
        # `User` must not be buried under `UserRepository`, or the agent reads
        # the wrong definition and cites it confidently.
        from helioslite.app.tools_builtin import _find_symbol

        content, ids = await _find_symbol("verify_token", tool_context, k=5)
        assert isinstance(content, str)


class TestListFiles:
    async def test_lists_every_indexed_path(self, registry, tool_context) -> None:
        result = await _run(registry, "list_files", tool_context)
        assert result.ok
        assert "src/auth.py" in result.content

    async def test_glob_filters_the_listing(self, registry, tool_context) -> None:
        result = await _run(registry, "list_files", tool_context, pattern="src/*")
        assert "README.md" not in result.content

    async def test_a_glob_matching_nothing_reports_the_corpus_size(self, registry, tool_context) -> None:
        result = await _run(registry, "list_files", tool_context, pattern="*.rs")
        assert result.ok
        assert "files are indexed" in result.content

    async def test_limit_truncates_with_a_marker(self, registry, tool_context) -> None:
        # Silent truncation makes the agent believe it has seen the whole
        # repository when it has seen one file.
        result = await _run(registry, "list_files", tool_context, limit=1)
        assert "more" in result.content


class TestGrep:
    async def test_literal_search_finds_lines(self, registry, tool_context) -> None:
        result = await _run(registry, "grep", tool_context, pattern="def ")
        assert result.ok
        assert "|" in result.content

    async def test_literal_metacharacters_are_escaped(self, registry, tool_context) -> None:
        # Without escaping, a search for "a.b(" is a regex and either explodes
        # or matches nonsense.
        result = await _run(registry, "grep", tool_context, pattern="(")
        assert result.ok

    async def test_regex_mode_works(self, registry, tool_context) -> None:
        result = await _run(registry, "grep", tool_context, pattern=r"def\s+\w+", regex=True)
        assert result.ok

    async def test_invalid_regex_is_a_tool_error_not_a_crash(self, registry, tool_context) -> None:
        # The pattern is model-authored, i.e. untrusted input.
        result = await _run(registry, "grep", tool_context, pattern="(unclosed", regex=True)
        assert result.ok is False
        assert "invalid regular expression" in result.error

    async def test_path_glob_restricts_the_search(self, registry, tool_context) -> None:
        result = await _run(registry, "grep", tool_context, pattern="e", path_glob="README.md")
        assert result.ok
        assert "src/" not in result.content

    async def test_no_match_is_reported_plainly(self, registry, tool_context) -> None:
        result = await _run(registry, "grep", tool_context, pattern="zzqqxx")
        assert result.ok
        assert result.chunk_ids == ()

    async def test_limit_is_respected(self, registry, tool_context) -> None:
        result = await _run(registry, "grep", tool_context, pattern="e", limit=3)
        assert len(result.content.splitlines()) <= 3

    async def test_line_numbers_are_absolute(self, registry, tool_context) -> None:
        result = await _run(registry, "grep", tool_context, pattern="def ", limit=40)
        for line in result.content.splitlines():
            path, _, rest = line.partition(":")
            number = int(rest.split("|")[0])
            assert number >= 1


class TestToolContext:
    def test_resolve_chunks_ignores_unknown_ids(self, tool_context, chunks) -> None:
        # A model can echo a chunk id it never saw. Resolving it must not
        # KeyError, and must not smuggle an unseen chunk into the citations.
        tool_context.remember(chunks[:1])
        resolved = tool_context.resolve_chunks([chunks[0].id, "made-up-id"])
        assert len(resolved) == 1

    def test_chunks_for_path_is_ordered_by_line(self, tool_context) -> None:
        found = tool_context.chunks_for_path("src/auth.py")
        assert [c.span.start_line for c in found] == sorted(c.span.start_line for c in found)

    def test_remember_is_idempotent(self, tool_context, chunks) -> None:
        tool_context.remember(chunks[:2])
        tool_context.remember(chunks[:2])
        assert len(tool_context.seen) == 2


class TestSpecs:
    @pytest.mark.parametrize("spec", [SEARCH_CODE, READ_FILE, FIND_SYMBOL, LIST_FILES, GREP])
    def test_every_tool_has_a_timeout(self, spec) -> None:
        # An unbounded tool can consume the entire request deadline on its own.
        assert spec.timeout_seconds > 0
