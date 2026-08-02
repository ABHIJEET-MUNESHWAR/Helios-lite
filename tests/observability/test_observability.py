"""Structured logging, metrics and tracing."""

from __future__ import annotations

import io
import json
import logging

import pytest

from helioslite.observability import (
    METRICS,
    CorrelationId,
    JsonFormatter,
    Metrics,
    Tracer,
    configure_logging,
    current_correlation_id,
    get_logger,
    redact,
    render_metrics,
    set_correlation_id,
)
from helioslite.observability.tracing import new_correlation_id


class TestRedaction:
    @pytest.mark.parametrize("key", ["password", "api_key", "authorization", "secret", "token"])
    def test_redacts_sensitive_keys(self, key: str) -> None:
        # A credential in a log line is a credential in every downstream log
        # sink, backup and screenshot. Redaction has to happen at emit time.
        assert redact({key: "hunter2"})[key] != "hunter2"

    def test_is_case_insensitive(self) -> None:
        assert redact({"API_KEY": "x"})["API_KEY"] != "x"

    def test_matches_substrings(self) -> None:
        assert redact({"model_api_key": "x"})["model_api_key"] != "x"

    def test_leaves_harmless_values_alone(self) -> None:
        assert redact({"query": "token bucket"})["query"] == "token bucket"

    def test_recurses_into_nested_structures(self) -> None:
        # Secrets are rarely at the top level; they arrive nested in a settings
        # dump or an upstream request body.
        payload = redact({"outer": {"inner": [{"password": "hunter2"}]}})
        assert payload["outer"]["inner"][0]["password"] != "hunter2"

    def test_caps_recursion_depth(self) -> None:
        # A self-referential or very deep structure must not blow the stack on
        # the logging path, of all places.
        deep: dict = {}
        node = deep
        for _ in range(50):
            node["next"] = {}
            node = node["next"]
        node["password"] = "hunter2"
        redact(deep, max_depth=6)

    def test_handles_scalars(self) -> None:
        assert redact("plain") == "plain"
        assert redact(42) == 42
        assert redact(None) is None

    def test_handles_sequences(self) -> None:
        assert redact(["a", "b"]) == ["a", "b"]


class TestCorrelationId:
    def test_defaults_to_something_usable(self) -> None:
        assert isinstance(CorrelationId.current(), str)

    def test_set_and_reset(self) -> None:
        token = CorrelationId.set("abc123")
        assert CorrelationId.current() == "abc123"
        CorrelationId.reset(token)
        assert CorrelationId.current() != "abc123"

    def test_new_ids_are_unique(self) -> None:
        assert new_correlation_id() != new_correlation_id()

    def test_set_correlation_id_generates_when_absent(self) -> None:
        # An inbound request with no header still needs an id, or its log lines
        # cannot be tied together at all.
        assert set_correlation_id(None)
        assert current_correlation_id()

    def test_an_oversized_id_is_truncated(self) -> None:
        # The value comes from an inbound header, so it is untrusted input; an
        # unbounded one would be copied into every log line of the request.
        assert len(set_correlation_id("x" * 5000)) <= 128


class TestJsonFormatter:
    def _emit(self, **kwargs) -> dict:
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(JsonFormatter(service="test-service"))
        logger = logging.getLogger("helioslite.test.formatter")
        logger.handlers = [handler]
        logger.propagate = False
        logger.setLevel(logging.INFO)
        logger.info("something happened", extra=kwargs)
        return json.loads(stream.getvalue())

    def test_emits_valid_json(self) -> None:
        # Log aggregation parses these. One unescaped newline in a message and
        # the whole line is dropped by the collector.
        assert self._emit()["message"] == "something happened"

    def test_includes_the_standard_fields(self) -> None:
        payload = self._emit()
        for field in ("timestamp", "level", "logger", "service", "message", "correlation_id"):
            assert field in payload

    def test_carries_structured_extras(self) -> None:
        assert self._emit(chunk_count=16)["chunk_count"] == 16

    def test_redacts_extras(self) -> None:
        assert self._emit(api_key="hunter2")["api_key"] != "hunter2"

    def test_includes_the_current_correlation_id(self) -> None:
        token = CorrelationId.set("corr-42")
        try:
            assert self._emit()["correlation_id"] == "corr-42"
        finally:
            CorrelationId.reset(token)

    def test_serialises_an_exception(self) -> None:
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(JsonFormatter())
        logger = logging.getLogger("helioslite.test.exception")
        logger.handlers = [handler]
        logger.propagate = False
        try:
            raise ValueError("boom")
        except ValueError:
            logger.exception("failed")
        payload = json.loads(stream.getvalue())
        assert "boom" in json.dumps(payload)

    def test_a_non_serialisable_extra_does_not_break_the_line(self) -> None:
        # Logging must never raise. An object with no JSON representation is a
        # perfectly ordinary thing to attach to a log record by accident.
        assert self._emit(thing=object())


class TestConfigureLogging:
    def test_is_idempotent(self) -> None:
        # Called from both the app factory and the worker entrypoint; without
        # handler replacement every line would be emitted twice.
        stream = io.StringIO()
        configure_logging(level="INFO", stream=stream)
        configure_logging(level="INFO", stream=stream)
        get_logger("helioslite.test.idempotent").info("once")
        assert stream.getvalue().count("\n") == 1

    def test_respects_the_level(self) -> None:
        stream = io.StringIO()
        configure_logging(level="WARNING", stream=stream)
        get_logger("helioslite.test.level").info("suppressed")
        assert stream.getvalue() == ""

    def test_get_logger_returns_a_logger(self) -> None:
        assert isinstance(get_logger("helioslite.test"), logging.Logger)


class TestMetrics:
    def test_a_fresh_registry_is_isolated(self) -> None:
        # Tests that share the global registry fail in whatever order exposes
        # the leftover counter first.
        metrics = Metrics()
        assert b"helioslite_queries_total" in metrics.render()

    def test_counters_increment(self) -> None:
        metrics = Metrics()
        metrics.queries_total.labels(outcome="answered").inc()
        assert b'outcome="answered"' in metrics.render()

    def test_histograms_observe(self) -> None:
        metrics = Metrics()
        metrics.query_seconds.observe(0.25)
        assert b"helioslite_query_seconds_bucket" in metrics.render()

    def test_labelled_histograms(self) -> None:
        metrics = Metrics()
        metrics.retrieval_seconds.labels(stage="lexical").observe(0.01)
        assert b'stage="lexical"' in metrics.render()

    def test_gauges_set(self) -> None:
        metrics = Metrics()
        metrics.index_documents.set(5)
        assert b"helioslite_index_documents" in metrics.render()

    def test_the_grounding_verdict_is_measurable(self) -> None:
        # The single most important operational signal: if groundedness falls,
        # the system is hallucinating and nobody would otherwise notice.
        metrics = Metrics()
        metrics.grounding_total.labels(verdict="grounded").inc()
        metrics.grounded_ratio.observe(0.95)
        rendered = metrics.render()
        assert b'verdict="grounded"' in rendered
        assert b"helioslite_grounded_ratio" in rendered

    def test_tool_metrics_are_labelled_by_tool_and_outcome(self) -> None:
        metrics = Metrics()
        metrics.tool_calls_total.labels(tool="search_code", outcome="ok").inc()
        metrics.tool_seconds.labels(tool="search_code").observe(0.02)
        assert b'tool="search_code"' in metrics.render()

    def test_upstream_and_breaker_state_are_exported(self) -> None:
        metrics = Metrics()
        metrics.upstream_calls_total.labels(dependency="model", outcome="ok").inc()
        metrics.circuit_state.labels(dependency="model").set(0)
        rendered = metrics.render()
        assert b'dependency="model"' in rendered

    def test_the_module_singleton_renders(self) -> None:
        assert b"helioslite" in render_metrics()

    def test_the_singleton_is_a_metrics_instance(self) -> None:
        assert isinstance(METRICS, Metrics)


class TestTracer:
    def test_a_span_records_its_duration(self, clock) -> None:
        tracer = Tracer(service="test", clock=clock)
        with tracer.span("retrieve") as span:
            clock.advance(0.5)
        assert span.duration == pytest.approx(0.5)

    def test_attributes_are_carried(self, clock) -> None:
        tracer = Tracer(service="test", clock=clock)
        with tracer.span("retrieve", k=8) as span:
            span.set(hits=3)
        assert span.attributes["k"] == 8
        assert span.attributes["hits"] == 3

    def test_a_failing_span_records_the_error_and_re_raises(self, clock) -> None:
        # A span that swallows the exception turns a failure into a trace that
        # looks successful — worse than having no trace at all.
        tracer = Tracer(service="test", clock=clock)
        with pytest.raises(ValueError):
            with tracer.span("retrieve") as span:
                raise ValueError("boom")
        assert span.error is not None

    def test_spans_nest(self, clock) -> None:
        tracer = Tracer(service="test", clock=clock)
        with tracer.span("outer") as outer:
            with tracer.span("inner") as inner:
                clock.advance(0.1)
            clock.advance(0.1)
        assert outer.duration >= inner.duration


class TestEvaluationMetrics:
    """The gauges the alert rules read.

    These exist because the worker exposes no HTTP port: the age of
    `helioslite_evaluation_last_run_timestamp` is the only signal that would
    reveal a silently dead worker, so a regression here removes an alert
    without removing the alert rule.
    """

    def test_a_passing_run_sets_the_gate_to_one(self) -> None:
        metrics = Metrics()
        metrics.record_evaluation({"mrr": 0.83}, passed=True, at=1_700_000_000.0)
        rendered = metrics.render().decode()
        assert "helioslite_evaluation_passed 1.0" in rendered

    def test_a_failing_run_sets_the_gate_to_zero(self) -> None:
        # Zero rather than "absent": an absent series makes the alert
        # expression evaluate to nothing, which never fires.
        metrics = Metrics()
        metrics.record_evaluation({"mrr": 0.1}, passed=False, at=1_700_000_000.0)
        assert "helioslite_evaluation_passed 0.0" in metrics.render().decode()

    def test_the_run_timestamp_is_exported(self) -> None:
        metrics = Metrics()
        metrics.record_evaluation({}, passed=True, at=1_700_000_000.0)
        assert "helioslite_evaluation_last_run_timestamp 1.7e+09" in metrics.render().decode()

    def test_each_metric_becomes_its_own_labelled_series(self) -> None:
        metrics = Metrics()
        metrics.record_evaluation({"mrr": 0.8333, "groundedness": 1.0}, passed=True, at=1_700_000_000.0)
        rendered = metrics.render().decode()
        assert 'helioslite_evaluation_metric{metric="mrr"} 0.8333' in rendered
        assert 'helioslite_evaluation_metric{metric="groundedness"} 1.0' in rendered

    def test_a_later_run_overwrites_rather_than_accumulates(self) -> None:
        # Gauges, not counters: quality is a level, and summing successive
        # evaluation scores would be meaningless.
        metrics = Metrics()
        metrics.record_evaluation({"mrr": 0.5}, passed=False, at=1.0)
        metrics.record_evaluation({"mrr": 0.9}, passed=True, at=2.0)
        rendered = metrics.render().decode()
        assert 'helioslite_evaluation_metric{metric="mrr"} 0.9' in rendered
        assert "helioslite_evaluation_passed 1.0" in rendered
