"""Documents, spans, chunks and citations."""

from __future__ import annotations

import pytest

from helioslite.domain.documents import (
    Chunk,
    Citation,
    Language,
    RankedList,
    ScoredChunk,
    SourceFile,
    Span,
    chunk_id,
    detect_language,
    identifiers,
)
from helioslite.domain.errors import ValidationError


class TestLanguageDetection:
    @pytest.mark.parametrize(
        ("path", "expected"),
        [
            ("src/main.py", Language.PYTHON),
            ("src/lib.rs", Language.RUST),
            ("app/page.tsx", Language.TYPESCRIPT),
            ("index.js", Language.JAVASCRIPT),
            ("main.go", Language.GO),
            ("App.java", Language.JAVA),
            ("README.md", Language.MARKDOWN),
            ("docker-compose.yml", Language.YAML),
            ("package.json", Language.JSON),
            ("schema.sql", Language.SQL),
            ("Makefile", Language.UNKNOWN),
        ],
    )
    def test_detects_by_suffix(self, path: str, expected: Language) -> None:
        assert detect_language(path) is expected

    def test_longest_suffix_wins(self) -> None:
        # `.d.ts` must not be mistaken for a plain `.ts` if both are known;
        # more importantly, `.tsx` must not resolve via `.ts`.
        assert detect_language("component.tsx") is Language.TYPESCRIPT

    def test_case_insensitive(self) -> None:
        assert detect_language("README.MD") is Language.MARKDOWN


class TestSourceFile:
    def test_lines_and_count(self) -> None:
        source = SourceFile(path="a.py", content="one\ntwo\nthree")
        assert source.line_count == 3
        assert source.lines[1] == "two"

    def test_slice_is_one_indexed_and_inclusive(self) -> None:
        source = SourceFile(path="a.py", content="1\n2\n3\n4\n5")
        assert source.slice(2, 4) == "2\n3\n4"

    def test_slice_clamps_out_of_range(self) -> None:
        source = SourceFile(path="a.py", content="1\n2")
        assert source.slice(1, 99) == "1\n2"

    def test_rejects_empty_path(self) -> None:
        with pytest.raises(ValidationError):
            SourceFile(path="", content="x")

    def test_rejects_nul_bytes(self) -> None:
        # A NUL byte means the "file" is a binary blob. Indexing it would
        # produce garbage tokens and, worse, garbage citations.
        with pytest.raises(ValidationError):
            SourceFile(path="a.bin", content="ab\x00cd")

    def test_empty_content_is_allowed(self) -> None:
        assert SourceFile(path="empty.py", content="").line_count in (0, 1)


class TestSpan:
    def test_length(self) -> None:
        assert Span(10, 20).length == 11

    def test_rejects_inverted(self) -> None:
        with pytest.raises(ValidationError):
            Span(20, 10)

    def test_rejects_zero_start(self) -> None:
        with pytest.raises(ValidationError):
            Span(0, 5)

    @pytest.mark.parametrize(
        ("a", "b", "expected"),
        [
            ((1, 5), (5, 9), True),
            ((1, 5), (6, 9), False),
            ((1, 10), (3, 4), True),
            ((3, 4), (1, 10), True),
        ],
    )
    def test_overlaps(self, a, b, expected) -> None:
        assert Span(*a).overlaps(Span(*b)) is expected

    def test_merge_spans_the_union(self) -> None:
        assert Span(1, 5).merge(Span(10, 12)) == Span(1, 12)

    def test_ordering(self) -> None:
        assert Span(1, 5) < Span(2, 3)


class TestChunkId:
    def test_is_deterministic(self) -> None:
        args = ("repo", "rev", "a.py", Span(1, 10))
        assert chunk_id(*args) == chunk_id(*args)

    def test_differs_on_any_component(self) -> None:
        base = chunk_id("repo", "rev", "a.py", Span(1, 10))
        assert base != chunk_id("repo2", "rev", "a.py", Span(1, 10))
        assert base != chunk_id("repo", "rev2", "a.py", Span(1, 10))
        assert base != chunk_id("repo", "rev", "b.py", Span(1, 10))
        assert base != chunk_id("repo", "rev", "a.py", Span(1, 11))

    def test_is_32_hex_characters(self) -> None:
        value = chunk_id("r", "v", "p", Span(1, 2))
        assert len(value) == 32
        assert all(c in "0123456789abcdef" for c in value)


def _chunk(**overrides) -> Chunk:
    defaults = dict(
        id="abc",
        repository="repo",
        revision="HEAD",
        path="src/a.py",
        span=Span(1, 10),
        content="def f():\n    return 1",
        language=Language.PYTHON,
    )
    defaults.update(overrides)
    return Chunk(**defaults)


class TestChunk:
    def test_label_is_a_locator(self) -> None:
        assert _chunk().label.startswith("src/a.py:1-10")

    def test_content_hash_tracks_content(self) -> None:
        assert _chunk().content_hash != _chunk(content="different").content_hash

    def test_with_tags_does_not_mutate(self) -> None:
        original = _chunk()
        tagged = original.with_tags("test")
        assert "test" in tagged.tags
        assert original.tags == ()

    def test_with_tags_deduplicates(self) -> None:
        assert _chunk(tags=("a",)).with_tags("a", "b").tags.count("a") == 1


class TestCitation:
    def test_locator_format(self) -> None:
        citation = Citation(repository="r", revision="v", path="src/a.py", span=Span(3, 9), quote="x")
        assert citation.locator == "src/a.py:3-9"

    def test_from_chunk_carries_provenance(self) -> None:
        chunk = _chunk()
        citation = Citation.from_chunk(chunk)
        assert citation.path == chunk.path
        assert citation.chunk_id == chunk.id
        assert citation.span == chunk.span

    def test_merged_with_unions_spans(self) -> None:
        chunk = _chunk()
        first = Citation.from_chunk(chunk)
        second = Citation.from_chunk(_chunk(span=Span(11, 20)))
        merged = first.merged_with(second)
        assert merged.span == Span(1, 20)

    def test_merging_different_files_is_rejected(self) -> None:
        # Silently merging citations across files would produce a locator that
        # points at code that does not exist.
        first = Citation.from_chunk(_chunk())
        second = Citation.from_chunk(_chunk(path="src/b.py"))
        with pytest.raises(ValidationError):
            first.merged_with(second)


class TestRankedList:
    def test_sorts_by_descending_score(self) -> None:
        ranked = RankedList.of(
            "test",
            (
                ScoredChunk(chunk=_chunk(id="low"), score=0.1),
                ScoredChunk(chunk=_chunk(id="high"), score=0.9),
            ),
        )
        assert ranked.ids() == ("high", "low")

    def test_ties_break_on_id_for_determinism(self) -> None:
        # Without a tiebreak, equal scores order by dict insertion, and the
        # evaluation harness starts producing different numbers per run.
        ranked = RankedList.of(
            "test",
            (
                ScoredChunk(chunk=_chunk(id="bbb"), score=0.5),
                ScoredChunk(chunk=_chunk(id="aaa"), score=0.5),
            ),
        )
        assert ranked.ids() == ("aaa", "bbb")

    def test_top_truncates(self) -> None:
        items = tuple(ScoredChunk(chunk=_chunk(id=f"c{i}"), score=float(i)) for i in range(10))
        assert len(RankedList.of("t", items).top(3)) == 3

    def test_rank_of_is_one_indexed(self) -> None:
        ranked = RankedList.of(
            "t",
            (
                ScoredChunk(chunk=_chunk(id="a"), score=2.0),
                ScoredChunk(chunk=_chunk(id="b"), score=1.0),
            ),
        )
        assert ranked.rank_of("a") == 1
        assert ranked.rank_of("b") == 2

    def test_rank_of_absent_is_none(self) -> None:
        assert RankedList.of("t", ()).rank_of("missing") is None

    def test_is_iterable_and_sized(self) -> None:
        items = (ScoredChunk(chunk=_chunk(), score=1.0),)
        ranked = RankedList.of("t", items)
        assert len(ranked) == 1
        assert len(list(ranked)) == 1


class TestIdentifiers:
    def test_extracts_code_identifiers(self) -> None:
        found = identifiers("def token_bucket(rate_per_second): return TokenBucket")
        assert "token_bucket" in found
        assert "TokenBucket" in found

    def test_ignores_punctuation(self) -> None:
        assert "" not in identifiers("a + b * c")
