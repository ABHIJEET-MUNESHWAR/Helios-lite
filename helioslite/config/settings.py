"""Typed settings, validated once at start-up.

The rule this file enforces: **a misconfigured process must fail to start, not
fail on the first request.** Every value is parsed and range-checked here, so a
typo in ``HELIOSLITE_RETRY_ATTEMPTS`` is a start-up crash with a precise message
rather than a ``ValueError`` at 3am inside a retry loop.

Environment variables rather than a config file, because the deployment target
is a container and the twelve-factor contract is the one every orchestrator
already speaks. A file would then need to be mounted, templated and secret-
managed separately.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic import ValidationError as PydanticValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from ..domain.errors import ConfigurationError

__all__ = ["Settings", "get_settings", "reset_settings"]

Environment = Literal["local", "test", "staging", "production"]


class Settings(BaseSettings):
    """Everything tunable, in one place, with defaults that work offline."""

    model_config = SettingsConfigDict(
        env_prefix="HELIOSLITE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    # ---- service ---------------------------------------------------------
    environment: Environment = "local"
    service_name: str = "helioslite"
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = "INFO"

    # ---- retrieval -------------------------------------------------------
    candidates_per_retriever: int = Field(default=60, ge=1, le=1000)
    fusion_top_k: int = Field(default=40, ge=1, le=500)
    rerank_top_k: int = Field(default=12, ge=1, le=200)
    final_k: int = Field(default=8, ge=1, le=100)
    diversity: float = Field(default=0.3, ge=0.0, le=1.0)
    embedding_dimensions: int = Field(default=384, ge=32, le=4096)

    # ---- chunking --------------------------------------------------------
    chunk_max_lines: int = Field(default=60, ge=5, le=1000)
    chunk_min_lines: int = Field(default=3, ge=1, le=100)
    chunk_overlap_lines: int = Field(default=8, ge=0, le=200)

    # ---- agent -----------------------------------------------------------
    agent_max_steps: int = Field(default=8, ge=1, le=64)
    agent_max_tool_calls: int = Field(default=16, ge=1, le=256)
    agent_max_seconds: float = Field(default=45.0, gt=0, le=600)
    agent_max_prompt_tokens: int = Field(default=24_000, ge=256)
    agent_max_completion_tokens: int = Field(default=4_000, ge=64)
    #: Refusing beats hallucinating. Default on, and overriding it should feel
    #: like a decision.
    refuse_when_ungrounded: bool = True
    min_supported_ratio: float = Field(default=0.6, ge=0.0, le=1.0)

    # ---- model provider --------------------------------------------------
    #: Empty means "use the deterministic scripted model". The demo, the tests
    #: and the evaluation harness therefore all run with no API key and no
    #: network — which is the only way an eval suite stays runnable in CI.
    model_provider: str = ""
    model_name: str = "gpt-4o-mini"
    model_base_url: str = "https://api.openai.com/v1"
    model_api_key: str = ""
    model_temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    # ---- resilience ------------------------------------------------------
    upstream_timeout_seconds: float = Field(default=20.0, gt=0, le=300)
    retry_attempts: int = Field(default=3, ge=1, le=10)
    retry_base_delay: float = Field(default=0.2, ge=0.0, le=30)
    retry_max_delay: float = Field(default=5.0, ge=0.0, le=120)
    circuit_failure_threshold: int = Field(default=5, ge=1, le=100)
    circuit_reset_seconds: float = Field(default=20.0, gt=0, le=600)
    rate_limit_per_second: float = Field(default=10.0, gt=0)
    rate_limit_burst: int = Field(default=20, ge=1)
    bulkhead_limit: int = Field(default=8, ge=1, le=1024)
    bulkhead_queue_limit: int = Field(default=32, ge=0, le=8192)

    # ---- storage ---------------------------------------------------------
    #: Empty means in-memory. Every layer above is written against a port, so
    #: this genuinely is a one-line switch rather than an aspiration.
    database_url: str = ""
    database_pool_min: int = Field(default=1, ge=1, le=100)
    database_pool_max: int = Field(default=10, ge=1, le=500)
    redis_url: str = ""
    cache_ttl_seconds: int = Field(default=300, ge=0, le=86_400)

    # ---- indexing --------------------------------------------------------
    index_workers: int = Field(default=4, ge=1, le=64)
    index_batch_size: int = Field(default=256, ge=1, le=10_000)
    max_file_bytes: int = Field(default=1_000_000, ge=1024)

    # ---- observability ---------------------------------------------------
    otel_endpoint: str = ""
    metrics_enabled: bool = True

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, value: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = value.upper()
        if upper not in allowed:
            raise ValueError(f"log_level must be one of {sorted(allowed)}")
        return upper

    def model_post_init(self, _context: object) -> None:
        # Cross-field rules pydantic cannot express per-field. Each one encodes
        # a funnel invariant that would otherwise degrade quality silently
        # rather than fail loudly.
        if self.final_k > self.rerank_top_k:
            raise ValueError("final_k must not exceed rerank_top_k")
        if self.rerank_top_k > self.fusion_top_k:
            raise ValueError("rerank_top_k must not exceed fusion_top_k")
        if self.chunk_overlap_lines >= self.chunk_max_lines:
            raise ValueError("chunk_overlap_lines must be less than chunk_max_lines")
        if self.chunk_min_lines > self.chunk_max_lines:
            raise ValueError("chunk_min_lines must not exceed chunk_max_lines")
        if self.database_pool_min > self.database_pool_max:
            raise ValueError("database_pool_min must not exceed database_pool_max")
        if self.retry_base_delay > self.retry_max_delay:
            raise ValueError("retry_base_delay must not exceed retry_max_delay")
        if self.model_provider and not self.model_api_key and self.environment == "production":
            # Only fatal in production: local development should be able to
            # point at a keyless proxy without ceremony.
            raise ValueError("model_api_key is required in production when model_provider is set")

    @property
    def uses_scripted_model(self) -> bool:
        return not self.model_provider

    @property
    def uses_postgres(self) -> bool:
        return bool(self.database_url)

    @property
    def uses_redis(self) -> bool:
        return bool(self.redis_url)

    def redacted(self) -> dict[str, object]:
        """Safe to log at start-up."""
        data = self.model_dump()
        for key in ("model_api_key", "database_url", "redis_url"):
            if data.get(key):
                data[key] = "[redacted]"
        return data


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load once, cached.

    Wrapping pydantic's error in ``ConfigurationError`` keeps a pydantic import
    out of every ``except`` clause in the codebase, so the settings library
    stays replaceable.
    """
    try:
        return Settings()
    except PydanticValidationError as exc:
        raise ConfigurationError("invalid configuration", errors=exc.errors()) from exc
    except ValueError as exc:
        raise ConfigurationError(str(exc)) from exc


def reset_settings() -> None:
    """Drop the cache. For tests that manipulate the environment."""
    get_settings.cache_clear()
