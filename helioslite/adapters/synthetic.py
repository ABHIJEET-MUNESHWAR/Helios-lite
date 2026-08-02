"""A deterministic corpus, a scripted model, and an evaluation suite.

Everything here exists so that the demo, the tests, the benchmarks and the
evaluation harness run **with no API key and no network**. That is not a
convenience — an evaluation suite that costs money and needs credentials is one
that stops running in CI within a month, and an agent system without a
continuously-running eval is an agent system whose quality nobody actually
knows.

The scripted model is not a mock. It implements the same ``LanguageModel``
port the real client does and makes real decisions from the observations it is
given: it searches, reads what came back, and composes an answer out of lines
it genuinely saw. It is a weaker reasoner than a frontier model, which is
exactly right for a regression baseline — if the *harness* breaks, these tests
fail, and they fail deterministically.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import AsyncIterator, Sequence

from ..domain.agent import Message, ModelResponse, Role
from ..domain.analyzer import DEFAULT_ANALYZER
from ..domain.documents import SourceFile
from ..domain.evaluation import EvalCase

__all__ = ["DEMO_FILES", "SyntheticRepositoryReader", "ScriptedModel", "eval_suite"]


# --------------------------------------------------------------------------
# A small, coherent repository: an auth service with a rate limiter and a cache.
# Small enough to reason about; realistic enough that retrieval has to work.
# --------------------------------------------------------------------------

_AUTH = '''\
"""Token issuing and verification."""

import hmac
import time
from dataclasses import dataclass

TOKEN_TTL_SECONDS = 3600
CLOCK_SKEW_SECONDS = 30


@dataclass(frozen=True)
class Token:
    subject: str
    issued_at: float
    expires_at: float
    signature: str

    @property
    def expired(self) -> bool:
        return self.expires_at < time.time() - CLOCK_SKEW_SECONDS


class TokenService:
    """Issues and verifies signed bearer tokens."""

    def __init__(self, secret: bytes, ttl_seconds: int = TOKEN_TTL_SECONDS):
        if len(secret) < 32:
            raise ValueError("secret must be at least 32 bytes")
        self._secret = secret
        self._ttl = ttl_seconds

    def issue(self, subject: str) -> Token:
        now = time.time()
        expires_at = now + self._ttl
        signature = self._sign(subject, expires_at)
        return Token(subject=subject, issued_at=now, expires_at=expires_at, signature=signature)

    def verify(self, token: Token) -> bool:
        """Verify a token. Returns False for expired or tampered tokens."""
        if token.expired:
            return False
        expected = self._sign(token.subject, token.expires_at)
        return hmac.compare_digest(expected, token.signature)

    def _sign(self, subject: str, expires_at: float) -> str:
        payload = f"{subject}:{expires_at}".encode()
        return hmac.new(self._secret, payload, "sha256").hexdigest()
'''

_RATE_LIMIT = '''\
"""Token bucket rate limiting."""

import time
from dataclasses import dataclass, field

DEFAULT_RATE = 10.0
DEFAULT_BURST = 20


@dataclass
class TokenBucket:
    """Refills continuously at rate_per_second up to burst tokens."""

    rate_per_second: float = DEFAULT_RATE
    burst: int = DEFAULT_BURST
    _tokens: float = field(default=0.0, init=False)
    _last_refill: float = field(default_factory=time.monotonic, init=False)

    def __post_init__(self) -> None:
        self._tokens = float(self.burst)

    def allow(self, cost: float = 1.0) -> bool:
        """Consume cost tokens if available. Returns False when rate limited."""
        self._refill()
        if self._tokens >= cost:
            self._tokens -= cost
            return True
        return False

    def retry_after(self, cost: float = 1.0) -> float:
        """Seconds until cost tokens will be available."""
        self._refill()
        deficit = max(0.0, cost - self._tokens)
        return deficit / self.rate_per_second

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_refill
        self._last_refill = now
        self._tokens = min(float(self.burst), self._tokens + elapsed * self.rate_per_second)
'''

_CACHE = '''\
"""A TTL cache with lazy expiry."""

import time
from dataclasses import dataclass, field

DEFAULT_TTL_SECONDS = 300


@dataclass
class TtlCache:
    """Entries expire lazily on read, so there is no sweeper task to supervise."""

    default_ttl: int = DEFAULT_TTL_SECONDS
    max_entries: int = 1000
    _entries: dict = field(default_factory=dict, init=False)
    hits: int = field(default=0, init=False)
    misses: int = field(default=0, init=False)

    def get(self, key):
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        value, expires_at = entry
        if expires_at <= time.time():
            del self._entries[key]
            self.misses += 1
            return None
        self.hits += 1
        return value

    def put(self, key, value, ttl=None):
        """Insert a value, evicting the oldest entry when full."""
        if len(self._entries) >= self.max_entries:
            oldest = next(iter(self._entries))
            del self._entries[oldest]
        self._entries[key] = (value, time.time() + (ttl or self.default_ttl))

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0
'''

_HANDLERS = '''\
"""HTTP handlers for the auth service."""

from dataclasses import dataclass

from .auth import TokenService
from .rate_limit import TokenBucket

UNAUTHORIZED = 401
TOO_MANY_REQUESTS = 429


@dataclass
class LoginHandler:
    """Handles POST /login. Rate limited per client address."""

    tokens: TokenService
    limiter: TokenBucket

    def handle(self, address: str, subject: str, password: str) -> tuple[int, dict]:
        if not self.limiter.allow():
            retry_after = self.limiter.retry_after()
            return TOO_MANY_REQUESTS, {"error": "rate limited", "retry_after": retry_after}
        if not self._check_password(subject, password):
            return UNAUTHORIZED, {"error": "invalid credentials"}
        token = self.tokens.issue(subject)
        return 200, {"token": token.signature, "expires_at": token.expires_at}

    def _check_password(self, subject: str, password: str) -> bool:
        return bool(subject) and len(password) >= 12
'''

_README = """\
# Example Service

An authentication service with token issuing, rate limiting and caching.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `TOKEN_TTL_SECONDS` | 3600 | How long an issued token remains valid. |
| `DEFAULT_RATE` | 10.0 | Sustained requests per second per client. |
| `DEFAULT_BURST` | 20 | Maximum burst size. |
| `DEFAULT_TTL_SECONDS` | 300 | Cache entry lifetime. |

## Behaviour

Login is rate limited before credentials are checked, so an attacker cannot use
failed logins to probe for valid usernames faster than the bucket allows.
Tokens are signed with HMAC-SHA256 and compared in constant time.
"""

DEMO_FILES: tuple[SourceFile, ...] = (
    SourceFile(path="src/auth.py", content=_AUTH, repository="example-service"),
    SourceFile(path="src/rate_limit.py", content=_RATE_LIMIT, repository="example-service"),
    SourceFile(path="src/cache.py", content=_CACHE, repository="example-service"),
    SourceFile(path="src/handlers.py", content=_HANDLERS, repository="example-service"),
    SourceFile(path="README.md", content=_README, repository="example-service"),
)


@dataclass(slots=True)
class SyntheticRepositoryReader:
    """A ``RepositoryReader`` over an in-memory file set."""

    files_: tuple[SourceFile, ...] = DEMO_FILES
    repository_: str = "example-service"
    revision_: str = "HEAD"

    @property
    def repository(self) -> str:
        return self.repository_

    @property
    def revision(self) -> str:
        return self.revision_

    async def files(self, *, include: Sequence[str] = (), exclude: Sequence[str] = ()) -> AsyncIterator[SourceFile]:
        for source in self.files_:
            yield source

    async def read(self, path: str) -> SourceFile | None:
        return next((f for f in self.files_ if f.path == path), None)


# --------------------------------------------------------------------------
# The scripted model
# --------------------------------------------------------------------------

_LOCATOR = re.compile(r"^(?P<path>[\w./\-]+):(?P<start>\d+)-(?P<end>\d+)$")
_NUMBERED_LINE = re.compile(r"^\s*(?P<line>\d+)\|\s?(?P<text>.*)$")
_STOPWORDS = frozenset(
    {
        "what",
        "which",
        "where",
        "when",
        "how",
        "why",
        "does",
        "do",
        "is",
        "are",
        "the",
        "a",
        "an",
        "of",
        "to",
        "in",
        "for",
        "and",
        "or",
        "on",
        "it",
        "this",
        "that",
        "with",
        "can",
        "you",
        "explain",
        "describe",
        "tell",
        "me",
        "about",
        "please",
        "happens",
        "happen",
    }
)


@dataclass(slots=True)
class ScriptedModel:
    """A deterministic ``LanguageModel``.

    Its policy is fixed and simple:

    1. First turn — search for the question.
    2. Second turn — if the search found nothing useful, say so and stop.
       Otherwise compose an answer from the lines actually returned, citing
       each source as ``[path:start-end]``.

    Composing the answer out of observed lines is what makes it *grounded by
    construction*, and therefore a fair exercise of the verification path: the
    verifier still has to find the support, and it still refuses when the
    corpus does not contain it.
    """

    name: str = "scripted"
    max_quotes: int = 3
    #: Minimum fraction of the question's content terms that must appear in the
    #: retrieved code before the model is willing to answer. Without this the
    #: model would happily compose a perfectly *grounded* answer out of
    #: irrelevant snippets — every sentence citable, the whole thing useless.
    #: Grounding checks that claims are supported; this checks that they are
    #: about the question. Both are needed.
    min_term_coverage: float = 0.34
    #: When set, the model claims something the evidence does not support. Used
    #: to prove the grounding verifier actually catches hallucinations rather
    #: than merely passing everything through.
    hallucinate: bool = False
    calls: int = field(default=0, init=False)

    async def decide(self, messages: Sequence[Message], tools: Sequence[dict]) -> ModelResponse:
        self.calls += 1
        question = next((m.content for m in messages if m.role is Role.USER), "")
        observations = [m.content for m in messages if m.role is Role.OBSERVATION]

        if not observations:
            return ModelResponse(
                tool="search_code",
                arguments={"query": _keywords(question) or question, "k": 6},
                reasoning="Searching the repository for code relevant to the question.",
                prompt_tokens=len(question.split()) + 120,
                completion_tokens=24,
            )

        evidence = _parse_observations(observations)
        if not evidence:
            return ModelResponse(
                answer="I could not find code in this repository that answers the question.",
                reasoning="No usable snippets came back.",
                prompt_tokens=200,
                completion_tokens=20,
            )

        if self.hallucinate:
            return ModelResponse(
                answer=(
                    "The service authenticates using OAuth2 device flow against an external "
                    "identity provider and stores refresh tokens in DynamoDB with a 90 day rotation."
                ),
                reasoning="(deliberately unsupported, for testing the verifier)",
                prompt_tokens=200,
                completion_tokens=40,
            )

        if _coverage(question, evidence) < self.min_term_coverage:
            return ModelResponse(
                answer=("The indexed repository does not contain code that answers this question. I will not guess."),
                reasoning="Retrieved snippets do not cover the question's terms.",
                prompt_tokens=300,
                completion_tokens=25,
            )

        return ModelResponse(
            answer=_compose(question, evidence[: self.max_quotes]),
            reasoning="Composing an answer from the retrieved snippets.",
            prompt_tokens=400,
            completion_tokens=90,
        )


def _terms(text: str) -> set[str]:
    """Stemmed, identifier-split content terms.

    Reusing the retrieval analyzer rather than a private tokenizer keeps the
    model's notion of "this snippet is about that question" identical to the
    index's, so a term that matched during retrieval cannot fail to match here.
    """
    return {t for t in DEFAULT_ANALYZER.analyze_query(text) if t not in _STOPWORDS}


def _coverage(question: str, evidence: Sequence[tuple[str, list[str]]]) -> float:
    wanted = _terms(question)
    if not wanted:
        return 1.0
    have = _terms(" ".join(line for _, lines in evidence for line in lines))
    return len(wanted & have) / len(wanted)


def _keywords(question: str) -> str:
    tokens = [t for t in re.findall(r"[A-Za-z_]{2,}", question) if t.lower() not in _STOPWORDS]
    return " ".join(tokens[:8])


def _parse_observations(observations: Sequence[str]) -> list[tuple[str, list[str]]]:
    """Recover ``(locator, lines)`` pairs from rendered tool output.

    Parsing the observation rather than reaching into the retriever is
    deliberate: the scripted model must be limited to what a real model can
    see, or the tests would validate a path production never takes.
    """
    found: list[tuple[str, list[str]]] = []
    for observation in observations:
        locator: str | None = None
        lines: list[str] = []
        for raw in observation.splitlines():
            stripped = raw.strip()
            if stripped.startswith("<observation") or stripped.startswith("</observation"):
                continue
            match = _LOCATOR.match(stripped)
            if match:
                if locator and lines:
                    found.append((locator, lines))
                locator, lines = stripped, []
                continue
            numbered = _NUMBERED_LINE.match(raw)
            if numbered and locator:
                text = numbered.group("text").strip()
                if text:
                    lines.append(text)
        if locator and lines:
            found.append((locator, lines))
    return found


def _compose(question: str, evidence: Sequence[tuple[str, list[str]]]) -> str:
    """Write an answer whose every sentence carries a citation.

    Only snippets that actually share a term with the question are cited.
    Citing all of them would be grounded — every quote is real — while still
    being wrong, because a citation is a claim that *this* code answers the
    question. Precision here is what makes the citations worth following.
    """
    wanted = _terms(question)

    relevant: list[tuple[int, str, list[str]]] = []
    for locator, lines in evidence:
        overlap = len(wanted & _terms(" ".join(lines)))
        if overlap:
            relevant.append((overlap, locator, lines))
    # Fall back to the top-ranked snippet rather than emitting a citation-free
    # answer: the verifier would refuse it, which would misreport a retrieval
    # problem as a grounding problem.
    if not relevant:
        relevant = [(0, evidence[0][0], evidence[0][1])]
    relevant.sort(key=lambda item: -item[0])

    sentences: list[str] = []
    for _, locator, lines in relevant:
        scored = sorted(lines, key=lambda line: -len(wanted & _terms(line)))
        best = next((line for line in scored if not line.startswith(("#", '"""', "'''"))), scored[0])
        sentences.append(f"{best.rstrip(':')} [{locator}]")
    return " ".join(sentences)


# --------------------------------------------------------------------------
# The evaluation suite
# --------------------------------------------------------------------------


def eval_suite() -> tuple[EvalCase, ...]:
    """Golden questions over :data:`DEMO_FILES`.

    Graded relevance (2 = the answer lives here, 1 = useful context) rather
    than binary, because binary relevance makes nDCG meaningless — it cannot
    distinguish "ranked the definitive file second" from "ranked a tangential
    file second".

    The last case is a *negative*: a question the corpus cannot answer. A suite
    with no negatives measures only recall, and a system that answers
    everything would score perfectly on it.
    """
    return (
        EvalCase(
            id="token-expiry",
            question="How long is an issued token valid for?",
            relevant_paths=("src/auth.py",),
            grades=(("src/auth.py", 2), ("README.md", 1)),
            expected_substring="TOKEN_TTL_SECONDS",
            tags=("config",),
        ),
        EvalCase(
            id="token-verification",
            question="How does token verification detect a tampered token?",
            relevant_paths=("src/auth.py",),
            grades=(("src/auth.py", 2),),
            expected_substring="compare_digest",
            tags=("security",),
        ),
        EvalCase(
            id="rate-limit-algorithm",
            question="What rate limiting algorithm is used and what is the burst size?",
            relevant_paths=("src/rate_limit.py",),
            grades=(("src/rate_limit.py", 2), ("README.md", 1), ("src/handlers.py", 1)),
            expected_substring="burst",
            tags=("behaviour",),
        ),
        EvalCase(
            id="rate-limit-retry-after",
            question="How is retry_after computed when a client is rate limited?",
            relevant_paths=("src/rate_limit.py",),
            grades=(("src/rate_limit.py", 2), ("src/handlers.py", 1)),
            expected_substring="deficit",
            tags=("behaviour",),
        ),
        EvalCase(
            id="cache-eviction",
            question="What happens when the cache is full and a new entry is inserted?",
            relevant_paths=("src/cache.py",),
            grades=(("src/cache.py", 2),),
            expected_substring="oldest",
            tags=("behaviour",),
        ),
        EvalCase(
            id="cache-expiry",
            question="Are expired cache entries removed by a background task?",
            relevant_paths=("src/cache.py",),
            grades=(("src/cache.py", 2), ("README.md", 1)),
            expected_substring="lazily",
            tags=("behaviour",),
        ),
        EvalCase(
            id="login-order",
            question="Is the rate limit checked before or after the password is verified?",
            relevant_paths=("src/handlers.py",),
            grades=(("src/handlers.py", 2), ("README.md", 2), ("src/rate_limit.py", 1)),
            expected_substring="rate limited",
            tags=("security", "behaviour"),
        ),
        EvalCase(
            id="unauthorized-status",
            question="What status code is returned for invalid credentials?",
            relevant_paths=("src/handlers.py",),
            grades=(("src/handlers.py", 2),),
            expected_substring="401",
            tags=("api",),
        ),
        EvalCase(
            id="secret-length",
            question="Is there a minimum length for the signing secret?",
            relevant_paths=("src/auth.py",),
            grades=(("src/auth.py", 2),),
            expected_substring="32",
            tags=("security",),
        ),
        EvalCase(
            id="absent-kafka",
            question="Which Kafka topics does this service publish billing events to?",
            relevant_paths=(),
            should_refuse=True,
            tags=("negative",),
        ),
    )
