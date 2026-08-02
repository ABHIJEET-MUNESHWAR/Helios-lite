"""Grounding: tying every sentence of an answer back to retrieved evidence.

This module is the reason the project exists. A language model asked about a
codebase will produce a fluent, plausible, confidently-worded answer whether or
not it has any evidence, and the failure is invisible to the reader — that is
precisely what makes it dangerous. An engineer who acts on a hallucinated claim
about a codebase loses an afternoon at best.

So the pipeline does not ask the model to be right. It asks the model to point
at lines, and then **checks the pointing**:

1. Split the answer into claims (sentences).
2. For each claim, find the retrieved chunk that best supports it.
3. Reject the claim if the best support is below a threshold.
4. Reject the *answer* if too few claims survive.

The verifier is lexical, not semantic. That is a real limitation — a correctly
paraphrased claim can be marked unsupported — and it is the right direction to
be wrong in: this check produces *false alarms*, not false assurances. A
semantic verifier built from the same model that wrote the answer would
cheerfully confirm its own hallucinations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .analyzer import DEFAULT_ANALYZER, Analyzer
from .documents import Chunk, Citation
from .errors import GroundingError, ValidationError

__all__ = [
    "Claim",
    "GroundingPolicy",
    "GroundingReport",
    "CitationVerifier",
    "split_claims",
    "merge_citations",
]

# Sentence splitting that does not shatter on code. A naive split on "." turns
# `config.timeout_ms` into two sentences and every claim about it into nonsense.
_SENTENCE = re.compile(
    r"""
    (?<=[.!?])          # after terminal punctuation
    (?![^(]*\))         # not inside parentheses
    (?<!\w\.\w.)        # not an abbreviation or dotted attribute
    \s+
    (?=[A-Z`*\-\d])     # next sentence starts plausibly
    """,
    re.VERBOSE,
)

# A citation marker the model is instructed to emit: [path.py:12-40]
_MARKER = re.compile(r"\[([^\[\]\s]+?):(\d+)(?:-(\d+))?\]")


def split_claims(answer: str) -> tuple[str, ...]:
    """Split an answer into individually checkable claims.

    Bullet lines are claims in their own right, and fenced code blocks are not
    claims at all — a code block is quoted evidence, and demanding that it be
    "supported" would reject every answer containing an example.
    """
    if not answer.strip():
        return ()

    without_code = re.sub(r"```.*?```", " ", answer, flags=re.DOTALL)

    claims: list[str] = []
    for block in without_code.split("\n"):
        stripped = block.strip()
        if not stripped:
            continue
        if stripped.startswith(("-", "*", "•")) or re.match(r"^\d+[.)]\s", stripped):
            claims.append(stripped.lstrip("-*•").strip())
            continue
        claims.extend(part.strip() for part in _SENTENCE.split(stripped) if part.strip())

    # Very short fragments ("Yes.", "In short:") assert nothing checkable and
    # would otherwise fail verification and sink an otherwise sound answer.
    return tuple(claim for claim in claims if len(claim.split()) >= 4)


@dataclass(frozen=True, slots=True)
class Claim:
    """One assertion, with whatever evidence was found for it."""

    text: str
    supported: bool
    support: float
    citation: Citation | None = None

    @property
    def status(self) -> str:
        return "supported" if self.supported else "unsupported"


@dataclass(frozen=True, slots=True)
class GroundingPolicy:
    """Thresholds for accepting an answer.

    The defaults are deliberately strict. A system that answers 70% of
    questions correctly and refuses the rest is useful; one that answers 100%
    of questions with 30% of them wrong is worse than nothing, because the
    reader cannot tell which is which.
    """

    #: Minimum term-overlap for a single claim to count as supported.
    min_claim_support: float = 0.34
    #: Minimum fraction of claims that must be supported.
    min_supported_ratio: float = 0.6
    #: An answer must cite at least this many distinct locations.
    min_citations: int = 1
    #: Refuse rather than return a weakly-grounded answer.
    refuse_when_ungrounded: bool = True

    def __post_init__(self) -> None:
        for name, value in (
            ("min_claim_support", self.min_claim_support),
            ("min_supported_ratio", self.min_supported_ratio),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValidationError(f"{name} must lie in [0, 1]", value=value)
        if self.min_citations < 0:
            raise ValidationError("min_citations must not be negative", value=self.min_citations)


@dataclass(frozen=True, slots=True)
class GroundingReport:
    """The verdict on one answer."""

    claims: tuple[Claim, ...]
    citations: tuple[Citation, ...]
    grounded: bool
    supported_ratio: float
    reason: str | None = None

    @property
    def supported_claims(self) -> int:
        return sum(1 for claim in self.claims if claim.supported)

    @property
    def unsupported(self) -> tuple[Claim, ...]:
        return tuple(claim for claim in self.claims if not claim.supported)

    def as_dict(self) -> dict[str, object]:
        return {
            "grounded": self.grounded,
            "supported_ratio": round(self.supported_ratio, 4),
            "claims": len(self.claims),
            "supported_claims": self.supported_claims,
            "citations": [c.locator for c in self.citations],
            **({"reason": self.reason} if self.reason else {}),
        }


@dataclass(slots=True)
class CitationVerifier:
    """Checks an answer against the evidence that was actually retrieved."""

    policy: GroundingPolicy = field(default_factory=GroundingPolicy)
    analyzer: Analyzer = DEFAULT_ANALYZER

    def verify(self, answer: str, evidence: tuple[Chunk, ...] | list[Chunk]) -> GroundingReport:
        """Produce a grounding report. Never raises for an ungrounded answer.

        Returning a report rather than raising lets the caller decide the
        policy — an interactive user may want to see a flagged answer, while a
        batch pipeline must not.
        """
        claims = split_claims(answer)
        if not claims:
            return GroundingReport(
                claims=(),
                citations=(),
                grounded=False,
                supported_ratio=0.0,
                reason="the answer contains no checkable claim",
            )
        if not evidence:
            return GroundingReport(
                claims=tuple(Claim(text=c, supported=False, support=0.0) for c in claims),
                citations=(),
                grounded=False,
                supported_ratio=0.0,
                reason="no evidence was retrieved",
            )

        # Pre-analyse each chunk once. Doing it inside the claim loop would be
        # O(claims × chunks) tokenisations for no reason.
        analysed = [(chunk, set(self.analyzer.analyze(chunk.content))) for chunk in evidence]
        declared = self._declared_citations(answer, evidence)

        checked: list[Claim] = []
        used: list[Citation] = []
        for text in claims:
            terms = set(self.analyzer.analyze(text))
            best_chunk: Chunk | None = None
            best_support = 0.0
            for chunk, chunk_terms in analysed:
                support = (len(terms & chunk_terms) / len(terms)) if terms else 0.0
                if support > best_support:
                    best_chunk, best_support = chunk, support

            supported = best_support >= self.policy.min_claim_support and best_chunk is not None
            citation = Citation.from_chunk(best_chunk, quote=best_chunk.content) if supported and best_chunk else None
            if citation is not None:
                used.append(citation)
            checked.append(Claim(text=text, supported=supported, support=round(best_support, 4), citation=citation))

        ratio = sum(1 for c in checked if c.supported) / len(checked)
        citations = merge_citations((*declared, *used))

        reason: str | None = None
        grounded = True
        if ratio < self.policy.min_supported_ratio:
            grounded = False
            reason = (
                f"only {ratio:.0%} of claims are supported by retrieved code "
                f"(threshold {self.policy.min_supported_ratio:.0%})"
            )
        elif len(citations) < self.policy.min_citations:
            grounded = False
            reason = f"answer cites {len(citations)} locations, at least {self.policy.min_citations} required"

        return GroundingReport(
            claims=tuple(checked),
            citations=citations,
            grounded=grounded,
            supported_ratio=ratio,
            reason=reason,
        )

    def enforce(self, answer: str, evidence: tuple[Chunk, ...] | list[Chunk]) -> GroundingReport:
        """Verify, and raise :class:`GroundingError` when the policy says refuse."""
        report = self.verify(answer, evidence)
        if not report.grounded and self.policy.refuse_when_ungrounded:
            raise GroundingError(
                report.reason or "answer is not grounded in the retrieved code",
                supported_ratio=round(report.supported_ratio, 4),
                claims=len(report.claims),
            )
        return report

    def _declared_citations(self, answer: str, evidence: tuple[Chunk, ...] | list[Chunk]) -> tuple[Citation, ...]:
        """Parse ``[path:start-end]`` markers the model emitted.

        A marker pointing at a file that was never retrieved is dropped, not
        trusted. Fabricating a citation is exactly as easy for a model as
        fabricating a claim, so a marker is a hint about *where to look*, never
        evidence in itself.
        """
        by_path: dict[str, list[Chunk]] = {}
        for chunk in evidence:
            by_path.setdefault(chunk.path, []).append(chunk)

        out: list[Citation] = []
        for match in _MARKER.finditer(answer):
            path, start_raw, end_raw = match.group(1), match.group(2), match.group(3)
            candidates = by_path.get(path)
            if not candidates:
                # Also accept a suffix match, since models often shorten paths.
                candidates = next(
                    (chunks for known, chunks in by_path.items() if known.endswith(path)),
                    None,
                )
            if not candidates:
                continue
            start = int(start_raw)
            end = int(end_raw) if end_raw else start
            covering = next(
                (c for c in candidates if c.span.start_line <= start and end <= c.span.end_line),
                candidates[0],
            )
            out.append(Citation.from_chunk(covering))
        return tuple(out)


def merge_citations(citations: tuple[Citation, ...] | list[Citation]) -> tuple[Citation, ...]:
    """Deduplicate and coalesce overlapping or adjacent citations.

    Adjacency counts as overlap (a gap of one line), because ``10-12`` and
    ``13-15`` describe one region to a human even though the intervals do not
    intersect.
    """
    by_file: dict[tuple[str, str, str], list[Citation]] = {}
    for citation in citations:
        by_file.setdefault((citation.repository, citation.revision, citation.path), []).append(citation)

    merged: list[Citation] = []
    for group in by_file.values():
        group.sort(key=lambda c: (c.span.start_line, c.span.end_line))
        current = group[0]
        for nxt in group[1:]:
            if nxt.span.start_line <= current.span.end_line + 1:
                current = current.merged_with(nxt)
            else:
                merged.append(current)
                current = nxt
        merged.append(current)

    merged.sort(key=lambda c: (c.path, c.span.start_line))
    return tuple(merged)
