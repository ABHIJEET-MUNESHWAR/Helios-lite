"""Configuration.

Configuration is a boundary, so it gets boundary treatment: every invariant
fails loudly at start-up rather than degrading quality silently at request
time, and nothing secret is ever printable.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError as PydanticValidationError

from helioslite.config.settings import Settings, get_settings, reset_settings
from helioslite.domain.errors import ConfigurationError


class TestDefaults:
    def test_defaults_construct(self) -> None:
        assert Settings().service_name == "helioslite"

    def test_the_retrieval_funnel_narrows_by_default(self) -> None:
        # Each stage must be no wider than the one before it, or the later
        # stages are doing nothing.
        settings = Settings()
        assert settings.final_k <= settings.rerank_top_k <= settings.fusion_top_k

    def test_settings_are_frozen(self) -> None:
        # Mutable configuration means two requests can observe different
        # values, which makes a bug report unreproducible.
        settings = Settings()
        with pytest.raises(Exception):
            settings.port = 9999  # type: ignore[misc]


class TestFieldValidation:
    @pytest.mark.parametrize("level", ["debug", "Info", "WARNING"])
    def test_log_levels_are_normalised_to_upper_case(self, level: str) -> None:
        assert Settings(log_level=level).log_level == level.upper()

    def test_an_unknown_log_level_is_rejected(self) -> None:
        # A typo'd level would otherwise silently fall back to a default and
        # hide exactly the logs somebody turned up to see.
        with pytest.raises(PydanticValidationError):
            Settings(log_level="LOUD")

    @pytest.mark.parametrize("port", [0, -1, 70000])
    def test_ports_are_bounded(self, port: int) -> None:
        with pytest.raises(PydanticValidationError):
            Settings(port=port)

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("diversity", 1.5),
            ("diversity", -0.1),
            ("min_supported_ratio", 1.1),
            ("embedding_dimensions", 16),
            ("agent_max_seconds", 0.0),
            ("retry_attempts", 0),
            ("rate_limit_per_second", 0.0),
            ("model_temperature", 3.0),
        ],
    )
    def test_out_of_range_values_are_rejected(self, field: str, value: object) -> None:
        with pytest.raises(PydanticValidationError):
            Settings(**{field: value})


class TestCrossFieldRules:
    def test_final_k_may_not_exceed_rerank_top_k(self) -> None:
        # Asking for more results than the reranker produced silently returns
        # fewer than requested, which reads as a retrieval regression.
        with pytest.raises(ValueError):
            Settings(final_k=50, rerank_top_k=12)

    def test_rerank_top_k_may_not_exceed_fusion_top_k(self) -> None:
        with pytest.raises(ValueError):
            Settings(rerank_top_k=100, fusion_top_k=40)

    def test_chunk_overlap_must_be_smaller_than_the_chunk(self) -> None:
        # Overlap >= size means chunking never advances — an infinite loop or
        # an explosion of duplicate chunks.
        with pytest.raises(ValueError):
            Settings(chunk_overlap_lines=60, chunk_max_lines=60)

    def test_chunk_min_may_not_exceed_chunk_max(self) -> None:
        with pytest.raises(ValueError):
            Settings(chunk_min_lines=100, chunk_max_lines=60)

    def test_pool_minimum_may_not_exceed_the_maximum(self) -> None:
        with pytest.raises(ValueError):
            Settings(database_pool_min=20, database_pool_max=10)

    def test_retry_base_delay_may_not_exceed_the_maximum(self) -> None:
        with pytest.raises(ValueError):
            Settings(retry_base_delay=10.0, retry_max_delay=5.0)

    def test_production_requires_an_api_key_when_a_provider_is_set(self) -> None:
        # Discovering a missing key from the first user request in production
        # is the most expensive possible time to discover it.
        with pytest.raises(ValueError):
            Settings(environment="production", model_provider="openai", model_api_key="")

    def test_local_development_may_omit_the_api_key(self) -> None:
        # A keyless local proxy should not need ceremony.
        assert Settings(environment="local", model_provider="openai", model_api_key="").model_provider

    def test_valid_cross_field_combinations_are_accepted(self) -> None:
        settings = Settings(fusion_top_k=40, rerank_top_k=20, final_k=10)
        assert settings.final_k == 10


class TestDerivedProperties:
    def test_no_provider_means_the_scripted_model(self) -> None:
        assert Settings(model_provider="").uses_scripted_model is True

    def test_a_provider_means_a_real_model(self) -> None:
        assert Settings(model_provider="openai").uses_scripted_model is False

    def test_postgres_is_used_only_when_a_url_is_set(self) -> None:
        assert Settings(database_url="").uses_postgres is False
        assert Settings(database_url="postgres://x").uses_postgres is True

    def test_redis_is_used_only_when_a_url_is_set(self) -> None:
        assert Settings(redis_url="").uses_redis is False
        assert Settings(redis_url="redis://x").uses_redis is True


class TestRedaction:
    def test_secrets_are_redacted(self) -> None:
        # These settings are logged at start-up. A key in a log line is a key
        # in every log aggregator, backup and screenshot forever after.
        redacted = Settings(
            model_api_key="sk-live-secret",
            database_url="postgres://user:pw@host/db",
            redis_url="redis://:pw@host",
        ).redacted()
        assert redacted["model_api_key"] == "[redacted]"
        assert redacted["database_url"] == "[redacted]"
        assert redacted["redis_url"] == "[redacted]"

    def test_no_secret_survives_anywhere_in_the_output(self) -> None:
        dumped = str(Settings(model_api_key="sk-live-secret").redacted())
        assert "sk-live-secret" not in dumped

    def test_empty_secrets_are_left_alone(self) -> None:
        # Rendering "[redacted]" for an unset value makes a missing key look
        # like a configured one during debugging.
        assert Settings(model_api_key="").redacted()["model_api_key"] == ""

    def test_non_secret_settings_survive(self) -> None:
        assert Settings().redacted()["service_name"] == "helioslite"


class TestEnvironmentLoading:
    def test_settings_are_read_from_the_prefixed_environment(self, monkeypatch) -> None:
        monkeypatch.setenv("HELIOSLITE_SERVICE_NAME", "from-env")
        reset_settings()
        try:
            assert get_settings().service_name == "from-env"
        finally:
            reset_settings()

    def test_settings_are_cached(self, monkeypatch) -> None:
        # Re-reading the environment per call would let configuration change
        # underneath a running request.
        reset_settings()
        try:
            assert get_settings() is get_settings()
        finally:
            reset_settings()

    def test_invalid_configuration_raises_a_domain_error(self, monkeypatch) -> None:
        # Wrapping pydantic's error keeps a pydantic import out of every
        # `except` clause, so the settings library stays replaceable.
        monkeypatch.setenv("HELIOSLITE_PORT", "not-a-port")
        reset_settings()
        try:
            with pytest.raises(ConfigurationError):
                get_settings()
        finally:
            reset_settings()

    def test_a_cross_field_failure_also_raises_a_domain_error(self, monkeypatch) -> None:
        monkeypatch.setenv("HELIOSLITE_FINAL_K", "100")
        monkeypatch.setenv("HELIOSLITE_RERANK_TOP_K", "12")
        reset_settings()
        try:
            with pytest.raises(ConfigurationError):
                get_settings()
        finally:
            reset_settings()
