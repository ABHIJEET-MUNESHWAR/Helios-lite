"""Tokenisation for source code.

General-purpose text analyzers are wrong about code in a specific, damaging
way: they treat ``getUserById`` as one opaque token, so a search for "user" does
not match it. Every retrieval failure that follows is then blamed on the
ranking function.

This analyzer therefore:

* splits ``camelCase``, ``PascalCase``, ``snake_case``, ``kebab-case`` and
  ``SCREAMING_SNAKE`` into their parts, **while keeping the original token** —
  an exact identifier match is the strongest signal there is and discarding it
  to gain recall would be a bad trade;
* keeps runs of digits attached to their word (``utf8``, ``sha256``), because
  splitting them produces a flood of meaningless ``8`` and ``256`` tokens;
* removes only stopwords that are noise *in code*, which is not the same list
  as for prose — ``if``, ``return`` and ``self`` carry almost no discriminative
  power, whereas ``not`` and ``no`` do;
* applies a deliberately conservative suffix stemmer, because aggressive
  stemming collapses ``parser`` and ``parse`` onto ``pars``, which is fine, but
  also ``routing`` and ``route`` onto ``rout``, which starts matching unrelated
  code.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

__all__ = ["Analyzer", "split_identifier", "DEFAULT_ANALYZER", "CODE_STOPWORDS"]


# Noise in code specifically. Keeping this list short is intentional: every
# entry is a term a user can no longer search for.
CODE_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "the",
        "of",
        "to",
        "in",
        "is",
        "it",
        "for",
        "on",
        "with",
        "as",
        "by",
        "at",
        "from",
        "that",
        "this",
        "be",
        "are",
        "was",
        "or",
        "if",
        "else",
        "elif",
        "then",
        "return",
        "self",
        "cls",
        "def",
        "let",
        "var",
        "const",
        "func",
        "fn",
        "pub",
        "use",
        "import",
        "export",
        "from_",
        "none",
        "null",
        "nil",
        "true",
        "false",
        "new",
        "class",
    }
)

_SPLIT = re.compile(
    r"""
    [A-Z]+(?=[A-Z][a-z])   # HTTPServer -> HTTP
    | [A-Z]?[a-z]+\d*      # getUser2  -> Get, User2
    | [A-Z]+\d*            # ID, UTF8
    | \d+                  # bare numbers
    """,
    re.VERBOSE,
)

_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")

# Suffixes stripped, longest first. Chosen to be reversible enough that a query
# and the code it targets land on the same stem in the common cases without
# over-collapsing distinct concepts.
_SUFFIXES: tuple[str, ...] = (
    "ization",
    "isation",
    "ations",
    "ation",
    "ings",
    "edly",
    "ers",
    "ing",
    "ies",
    "es",
    "ed",
    "s",
)


@lru_cache(maxsize=8192)
def split_identifier(token: str) -> tuple[str, ...]:
    """Split an identifier into parts, lowercased.

    Cached because a corpus of any size re-sees the same identifiers constantly
    — ``self``, ``config``, ``result`` — and the regex work is not free.

    >>> split_identifier("getUserByID")
    ('get', 'user', 'by', 'id')
    >>> split_identifier("HTTP_MAX_RETRIES")
    ('http', 'max', 'retries')
    """
    parts: list[str] = []
    for piece in re.split(r"[_\-.]+", token):
        if not piece:
            continue
        found = _SPLIT.findall(piece)
        parts.extend(found if found else [piece])
    return tuple(part.lower() for part in parts if part)


def _stem(word: str) -> str:
    # Never stem below four characters: the result stops being a word and
    # starts colliding with unrelated short identifiers.
    if len(word) <= 4:
        return word
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


@dataclass(frozen=True, slots=True)
class Analyzer:
    """Turns text into scoring terms.

    Frozen and side-effect free, so the same analyzer instance is safely shared
    between the indexer and the query path. Using *different* analyzers for
    indexing and querying is the classic silent-zero-results bug, which is why
    there is one type and one default instance rather than two configurations.
    """

    lowercase: bool = True
    split_identifiers: bool = True
    remove_stopwords: bool = True
    stem: bool = True
    min_length: int = 2

    def analyze(self, text: str) -> list[str]:
        terms: list[str] = []
        for raw in _TOKEN.findall(text):
            token = raw.lower() if self.lowercase else raw

            if self.split_identifiers:
                parts = split_identifier(raw)
                # The whole identifier is kept alongside its parts, so an exact
                # match on `getUserById` still outweighs a partial match on
                # `user`, and idf does the weighting for us.
                if len(parts) > 1:
                    terms.append(token)
                    terms.extend(parts)
                else:
                    terms.append(token)
            else:
                terms.append(token)

        out: list[str] = []
        for term in terms:
            if len(term) < self.min_length:
                continue
            if self.remove_stopwords and term in CODE_STOPWORDS:
                continue
            out.append(_stem(term) if self.stem else term)
        return out

    def analyze_query(self, text: str) -> list[str]:
        """Query-side analysis.

        Identical to document-side analysis by construction. It exists as a
        separate method purely so the symmetry is explicit at every call site
        and cannot drift apart later.
        """
        return self.analyze(text)


DEFAULT_ANALYZER = Analyzer()
