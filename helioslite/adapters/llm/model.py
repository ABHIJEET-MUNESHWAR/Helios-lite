"""An OpenAI-compatible chat-completions client, behind the ``LanguageModel`` port.

OpenAI-compatible rather than provider-specific because that wire format is now
the de-facto interface — vLLM, Ollama, Together, Groq, Azure and OpenAI itself
all speak it, so ``model_base_url`` is the only thing that changes between them.
A provider-specific SDK would have bought nothing and cost a dependency plus a
rewrite per provider.

Every call goes through a :class:`ResiliencePolicy`. There is no unprotected
path to the network in this file, because the one call site that forgets is the
one that takes production down.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Sequence

import httpx

from ...domain.agent import Message, ModelResponse, Role
from ...domain.errors import UpstreamError, ValidationError
from ...observability.logging import get_logger
from ...observability.metrics import METRICS
from ...resilience.resilience import ResiliencePolicy

__all__ = ["HttpLanguageModel", "parse_response"]

_logger = get_logger("helioslite.llm")

#: Chat roles the API understands. The agent's OBSERVATION role has no wire
#: equivalent, so it is mapped to `user` — tool output is, from the model's
#: point of view, something the environment told it.
_ROLE_MAP = {
    Role.SYSTEM: "system",
    Role.USER: "user",
    Role.ASSISTANT: "assistant",
    Role.OBSERVATION: "user",
}


@dataclass(slots=True)
class HttpLanguageModel:
    """Calls a chat-completions endpoint with tool schemas attached."""

    base_url: str
    api_key: str
    model_name: str = "gpt-4o-mini"
    temperature: float = 0.0
    policy: ResiliencePolicy = field(default_factory=lambda: ResiliencePolicy(name="model"))
    client: httpx.AsyncClient | None = None
    #: Charged per million tokens, in micro-cents, so the arithmetic stays in
    #: integers. Floating-point money stops reconciling the moment it is summed.
    prompt_microcents_per_million: int = 15_000
    completion_microcents_per_million: int = 60_000

    def __post_init__(self) -> None:
        if not self.base_url:
            raise ValidationError("base_url is required")

    @property
    def name(self) -> str:
        return self.model_name

    async def decide(self, messages: Sequence[Message], tools: Sequence[dict[str, Any]]) -> ModelResponse:
        payload = {
            "model": self.model_name,
            "messages": [{"role": _ROLE_MAP[m.role], "content": m.content} for m in messages],
            # Zero by default: this is a retrieval task, not a creative one, and
            # a reproducible answer is worth more than a varied one.
            "temperature": self.temperature,
        }
        if tools:
            payload["tools"] = [{"type": "function", "function": schema} for schema in tools]
            payload["tool_choice"] = "auto"

        async def call() -> dict[str, Any]:
            client = self.client or httpx.AsyncClient(timeout=self.policy.timeout_seconds)
            owned = self.client is None
            try:
                response = await client.post(
                    f"{self.base_url.rstrip('/')}/chat/completions",
                    json=payload,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                )
            except httpx.HTTPError as exc:
                # No status means the request never landed, which is retryable
                # by definition — the server cannot have acted on it.
                raise UpstreamError(f"model request failed: {exc}", status=None) from exc
            finally:
                if owned:
                    await client.aclose()

            if response.status_code >= 400:
                raise UpstreamError(
                    f"model returned {response.status_code}",
                    status=response.status_code,
                    # Truncated: an upstream error body can be a full HTML page,
                    # and it must not be able to flood the logs.
                    body=response.text[:500],
                )
            try:
                return response.json()
            except json.JSONDecodeError as exc:
                raise UpstreamError("model returned malformed JSON", status=response.status_code) from exc

        with_metrics = _timed(call)
        body = await self.policy.run(with_metrics)
        return parse_response(
            body,
            prompt_rate=self.prompt_microcents_per_million,
            completion_rate=self.completion_microcents_per_million,
        )


def _timed(call):
    async def wrapper():
        import time

        started = time.monotonic()
        try:
            result = await call()
        except Exception:
            METRICS.upstream_calls_total.labels(dependency="model", outcome="error").inc()
            raise
        finally:
            METRICS.upstream_seconds.labels(dependency="model").observe(time.monotonic() - started)
        METRICS.upstream_calls_total.labels(dependency="model", outcome="ok").inc()
        return result

    return wrapper


def parse_response(
    body: dict[str, Any],
    *,
    prompt_rate: int = 0,
    completion_rate: int = 0,
) -> ModelResponse:
    """Turn a chat-completions body into a :class:`ModelResponse`.

    Pure and separately testable, which is the point of splitting it out: the
    interesting failure modes here are malformed tool arguments and missing
    fields, and none of them need a network to reproduce.
    """
    choices = body.get("choices") or []
    if not choices:
        raise UpstreamError("model response contained no choices")

    message = choices[0].get("message") or {}
    usage = body.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    completion_tokens = int(usage.get("completion_tokens", 0))
    microcents = (prompt_tokens * prompt_rate + completion_tokens * completion_rate) // 1_000_000

    tool_calls = message.get("tool_calls") or []
    if tool_calls:
        function = tool_calls[0].get("function") or {}
        raw_arguments = function.get("arguments") or "{}"
        try:
            arguments = json.loads(raw_arguments) if isinstance(raw_arguments, str) else dict(raw_arguments)
        except json.JSONDecodeError:
            # Models do emit invalid JSON. Surfacing it as an empty argument set
            # lets the tool's own validation produce a message the model can
            # act on, which recovers far more often than aborting the run.
            _logger.warning("model emitted invalid tool arguments", extra={"raw": str(raw_arguments)[:200]})
            arguments = {}
        return ModelResponse(
            tool=str(function.get("name") or ""),
            arguments=arguments if isinstance(arguments, dict) else {},
            reasoning=str(message.get("content") or ""),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            microcents=microcents,
        )

    content = str(message.get("content") or "").strip()
    if not content:
        raise UpstreamError("model returned neither a tool call nor an answer")

    return ModelResponse(
        answer=content,
        reasoning="",
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        microcents=microcents,
    )
