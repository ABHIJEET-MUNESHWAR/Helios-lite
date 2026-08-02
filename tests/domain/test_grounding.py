"""Citation verification — the guard that turns fluency into evidence."""

from __future__ import annotations

import pytest

from helioslite.domain.documents import Chunk, Citation, Language, Span
from helioslite.domain.errors import GroundingError
from helioslite.domain.grounding import (
    CitationVerifier,
    GroundingPolicy,
    GroundingReport,
    merge_citations,
    split_claims,
)


def _chunk(path: str, content: str, start: int = 1, end: int = 10) -> Chunk:
    return Chunk(
        id=f"{path}:{start}",
        repository="r",
        revision="HEAD",
        path=path,
        span=Span(start, end),
        content=content,
        language=Language.PYTHON,
    )


AUTH = _chunk("src/auth.py", "TOKEN_TTL_SECONDS = 3600\nCLOCK_SKEW_SECONDS = 30\n", 1, 10)
RATE = _chunk("src/rate_limit.py", "DEFAULT_RATE = 10.0\nDEFAULT_BURST = 20\n", 1, 8)


class TestSplitClaims:
    def test_splits_on_sentence_boundaries(self) -> None:
        claims = split_claims("Tokens live 3600 seconds. Skew is 30 seconds.")
        assert len(claims) == 2

    def test_splits_on_bullets(self) -> None:
        claims = split_claims("- Tokens live 3600 seconds\n- Skew is 30 seconds")
        assert len(claims) == 2

    def test_ignores_blank_and_trivial_fragments(self) -> None:
        assert split_claims("   \n\n  ") == ()

    def test_does_not_split_on_decimal_points(self) -> None:
        # "the rate is 10.0 requests" is one claim, not two. Splitting it
        # produces a fragment that can never be supported by anything.
        assert len(split_claims("The default rate is 10.0 requests per second.")) == 1

    def test_preserves_claim_text(self) -> None:
        claims = split_claims("Tokens expire after exactly one hour.")
        assert "expire" in claims[0]

    def test_drops_fragments_too_short_to_check(self) -> None:
        # "Yes." or "In short:" assert nothing verifiable. Keeping them would
        # sink an otherwise sound answer on a fragment nobody meant as a claim.
        assert split_claims("Yes. In short:") == ()


class TestCitationVerifier:
    def test_accepts_a_supported_answer(self) -> None:
        report = CitationVerifier().verify(
            "TOKEN_TTL_SECONDS is 3600 seconds [src/auth.py:1-10].",
            evidence=(AUTH,),
        )
        assert report.grounded is True
        assert report.citations

    def test_rejects_an_answer_with_no_citations(self) -> None:
        report = CitationVerifier().verify("Tokens last an hour.", evidence=(AUTH,))
        assert report.grounded is False
        assert report.reason

    def test_drops_a_fabricated_file_path(self) -> None:
        # The most dangerous failure mode: a confident answer pointing at a file
        # that does not exist. A marker is a hint about where to look, never
        # evidence in itself, so an unretrievable path is discarded outright.
        report = CitationVerifier().verify(
            "TOKEN_TTL_SECONDS is 3600 seconds [src/nonexistent.py:1-5].",
            evidence=(AUTH,),
        )
        assert all(c.path != "src/nonexistent.py" for c in report.citations)

    def test_rejects_a_claim_unsupported_by_its_citation(self) -> None:
        report = CitationVerifier().verify(
            "The service publishes to a Kafka topic named orders [src/auth.py:1-10].",
            evidence=(AUTH,),
        )
        assert report.grounded is False

    def test_supported_ratio_is_bounded(self) -> None:
        report = CitationVerifier().verify(
            "TOKEN_TTL_SECONDS is 3600 [src/auth.py:1-10]. Kafka handles orders [src/auth.py:1-10].",
            evidence=(AUTH,),
        )
        assert 0.0 <= report.supported_ratio <= 1.0

    def test_a_partly_supported_answer_fails_a_strict_policy(self) -> None:
        answer = "TOKEN_TTL_SECONDS is 3600 [src/auth.py:1-10]. Kafka handles orders [src/auth.py:1-10]."
        strict = CitationVerifier(policy=GroundingPolicy(min_supported_ratio=0.99))
        lenient = CitationVerifier(policy=GroundingPolicy(min_supported_ratio=0.1))
        assert strict.verify(answer, evidence=(AUTH,)).grounded is False
        assert lenient.verify(answer, evidence=(AUTH,)).grounded is True

    def test_citations_are_deduplicated_and_merged(self) -> None:
        report = CitationVerifier().verify(
            "TTL is 3600 [src/auth.py:1-10]. Skew is 30 [src/auth.py:1-10].",
            evidence=(AUTH,),
        )
        assert len(report.citations) == 1

    def test_multiple_files_are_all_cited(self) -> None:
        report = CitationVerifier().verify(
            "TTL is 3600 [src/auth.py:1-10]. The default rate is 10.0 [src/rate_limit.py:1-8].",
            evidence=(AUTH, RATE),
        )
        assert {c.path for c in report.citations} == {"src/auth.py", "src/rate_limit.py"}

    def test_never_raises_on_hostile_input(self) -> None:
        # `verify` is on the answer path. If it can throw, a malformed model
        # response becomes a 500 instead of a refusal.
        verifier = CitationVerifier()
        for answer in ("", "[", "[:::]", "[src/auth.py:notanumber]", "[src/auth.py:9-1]", "\x00"):
            assert isinstance(verifier.verify(answer, evidence=(AUTH,)), GroundingReport)

    def test_empty_evidence_cannot_ground_anything(self) -> None:
        report = CitationVerifier().verify("TTL is 3600 [src/auth.py:1-10].", evidence=())
        assert report.grounded is False

    def test_enforce_returns_the_report_when_grounded(self) -> None:
        report = CitationVerifier().enforce("TOKEN_TTL_SECONDS is 3600 seconds [src/auth.py:1-10].", evidence=(AUTH,))
        assert report.grounded is True

    def test_enforce_raises_when_ungrounded(self) -> None:
        with pytest.raises(GroundingError):
            CitationVerifier().enforce("No idea about that, honestly.", evidence=(AUTH,))

    def test_enforce_can_pass_through_when_configured(self) -> None:
        # Some deployments want the ungrounded draft plus a warning rather than
        # a refusal; the policy makes that an explicit, auditable choice.
        policy = GroundingPolicy(refuse_when_ungrounded=False)
        report = CitationVerifier(policy=policy).enforce("No idea about that, honestly.", evidence=(AUTH,))
        assert report.grounded is False

    def test_min_citations_policy(self) -> None:
        policy = GroundingPolicy(min_citations=2)
        report = CitationVerifier(policy=policy).verify("TTL is 3600 [src/auth.py:1-10].", evidence=(AUTH,))
        assert report.grounded is False

    def test_report_serialises(self) -> None:
        report = CitationVerifier().verify("TOKEN_TTL_SECONDS is 3600 seconds [src/auth.py:1-10].", evidence=(AUTH,))
        payload = report.as_dict()
        assert payload["grounded"] is True
        assert isinstance(payload["supported_ratio"], float)
        assert payload["citations"] == ["src/auth.py:1-10"]

    def test_report_exposes_the_unsupported_claims(self) -> None:
        # Naming *which* sentence failed is what makes a refusal actionable
        # rather than merely frustrating.
        report = CitationVerifier(policy=GroundingPolicy(min_supported_ratio=0.99)).verify(
            "TOKEN_TTL_SECONDS is 3600 seconds [src/auth.py:1-10]. "
            "The service publishes orders onto a Kafka topic [src/auth.py:1-10].",
            evidence=(AUTH,),
        )
        assert report.unsupported
        assert report.supported_claims < len(report.claims)


class TestMergeCitations:
    def test_merges_overlapping_spans_in_one_file(self) -> None:
        merged = merge_citations(
            (
                Citation(repository="r", revision="v", path="a.py", span=Span(1, 10), quote="x"),
                Citation(repository="r", revision="v", path="a.py", span=Span(8, 20), quote="y"),
            )
        )
        assert len(merged) == 1
        assert merged[0].span == Span(1, 20)

    def test_keeps_distant_spans_separate(self) -> None:
        # Merging line 1-10 with line 500-510 would produce a citation claiming
        # 510 lines of support that nobody ever read.
        merged = merge_citations(
            (
                Citation(repository="r", revision="v", path="a.py", span=Span(1, 10), quote="x"),
                Citation(repository="r", revision="v", path="a.py", span=Span(500, 510), quote="y"),
            )
        )
        assert len(merged) == 2

    def test_keeps_files_separate(self) -> None:
        merged = merge_citations(
            (
                Citation(repository="r", revision="v", path="a.py", span=Span(1, 10), quote="x"),
                Citation(repository="r", revision="v", path="b.py", span=Span(1, 10), quote="y"),
            )
        )
        assert len(merged) == 2

    def test_empty(self) -> None:
        assert merge_citations(()) == ()

    def test_output_is_stably_ordered(self) -> None:
        citations = (
            Citation(repository="r", revision="v", path="b.py", span=Span(1, 4), quote="x"),
            Citation(repository="r", revision="v", path="a.py", span=Span(1, 4), quote="y"),
        )
        assert [c.path for c in merge_citations(citations)] == ["a.py", "b.py"]
