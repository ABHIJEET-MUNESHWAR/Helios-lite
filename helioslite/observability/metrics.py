"""Prometheus metrics.

Instrumented along RED (rate, errors, duration) for every request-shaped
operation and USE (utilisation, saturation, errors) for every bounded resource
— the bulkhead, the token bucket, the index.

The metric set is deliberately small. Every series costs cardinality in the
scrape target and money in the time-series database, and a dashboard with
sixty panels is one nobody reads. Labels are bounded by construction: no user
input, no query text, no chunk id ever becomes a label value.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

__all__ = ["Metrics", "METRICS", "render_metrics"]

# Buckets tuned to what this system actually does. Retrieval is single-digit
# milliseconds; an agent run with several model calls is seconds. One shared
# bucket set would waste resolution at both ends.
_FAST_BUCKETS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5)
_SLOW_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 45.0, 90.0)


@dataclass(slots=True)
class Metrics:
    """All instruments, on an explicit registry.

    An explicit registry rather than the global default, so tests can build a
    fresh instance without ``Duplicated timeseries`` errors and without leaking
    counts between test cases.
    """

    registry: CollectorRegistry = field(default_factory=CollectorRegistry)

    queries_total: Counter = field(init=False)
    query_seconds: Histogram = field(init=False)
    retrieval_seconds: Histogram = field(init=False)
    retrieved_chunks: Histogram = field(init=False)
    agent_steps: Histogram = field(init=False)
    agent_stops_total: Counter = field(init=False)
    tool_calls_total: Counter = field(init=False)
    tool_seconds: Histogram = field(init=False)
    grounding_total: Counter = field(init=False)
    grounded_ratio: Histogram = field(init=False)
    tokens_total: Counter = field(init=False)
    cost_microcents_total: Counter = field(init=False)
    index_chunks: Gauge = field(init=False)
    index_documents: Gauge = field(init=False)
    indexing_seconds: Histogram = field(init=False)
    upstream_calls_total: Counter = field(init=False)
    upstream_seconds: Histogram = field(init=False)
    circuit_state: Gauge = field(init=False)
    bulkhead_waiting: Gauge = field(init=False)
    rate_limit_tokens: Gauge = field(init=False)
    events_published_total: Counter = field(init=False)
    evaluation_passed: Gauge = field(init=False)
    evaluation_last_run_timestamp: Gauge = field(init=False)
    evaluation_metric: Gauge = field(init=False)

    def __post_init__(self) -> None:
        r = self.registry

        self.queries_total = Counter(
            "helioslite_queries_total", "Questions received, by outcome.", ["outcome"], registry=r
        )
        self.query_seconds = Histogram(
            "helioslite_query_seconds", "End-to-end question latency.", buckets=_SLOW_BUCKETS, registry=r
        )
        self.retrieval_seconds = Histogram(
            "helioslite_retrieval_seconds",
            "Retrieval latency by stage.",
            ["stage"],
            buckets=_FAST_BUCKETS,
            registry=r,
        )
        self.retrieved_chunks = Histogram(
            "helioslite_retrieved_chunks",
            "Chunks surviving to the final evidence set.",
            buckets=(1, 2, 4, 6, 8, 12, 20, 40),
            registry=r,
        )
        self.agent_steps = Histogram(
            "helioslite_agent_steps",
            "Loop iterations per run. A rising p95 means the agent is thrashing.",
            buckets=(1, 2, 3, 4, 6, 8, 12, 16),
            registry=r,
        )
        self.agent_stops_total = Counter(
            "helioslite_agent_stops_total",
            "Runs by terminal state — the single most diagnostic series here.",
            ["reason"],
            registry=r,
        )
        self.tool_calls_total = Counter(
            "helioslite_tool_calls_total", "Tool invocations.", ["tool", "outcome"], registry=r
        )
        self.tool_seconds = Histogram(
            "helioslite_tool_seconds", "Tool latency.", ["tool"], buckets=_FAST_BUCKETS, registry=r
        )
        self.grounding_total = Counter(
            "helioslite_grounding_total", "Answers by grounding verdict.", ["verdict"], registry=r
        )
        self.grounded_ratio = Histogram(
            "helioslite_grounded_ratio",
            "Fraction of claims supported by retrieved code.",
            buckets=(0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0),
            registry=r,
        )
        self.tokens_total = Counter("helioslite_tokens_total", "Model tokens consumed.", ["kind"], registry=r)
        self.cost_microcents_total = Counter(
            "helioslite_cost_microcents_total",
            "Spend in integer micro-cents. Integer because money in floats stops reconciling.",
            registry=r,
        )
        self.index_chunks = Gauge("helioslite_index_chunks", "Chunks indexed.", ["index"], registry=r)
        self.index_documents = Gauge("helioslite_index_documents", "Files indexed.", registry=r)
        self.indexing_seconds = Histogram(
            "helioslite_indexing_seconds", "Indexing duration.", buckets=_SLOW_BUCKETS, registry=r
        )
        self.upstream_calls_total = Counter(
            "helioslite_upstream_calls_total", "Calls to dependencies.", ["dependency", "outcome"], registry=r
        )
        self.upstream_seconds = Histogram(
            "helioslite_upstream_seconds", "Dependency latency.", ["dependency"], buckets=_SLOW_BUCKETS, registry=r
        )
        self.circuit_state = Gauge(
            "helioslite_circuit_state",
            "Breaker state: 0 closed, 1 half-open, 2 open.",
            ["dependency"],
            registry=r,
        )
        self.bulkhead_waiting = Gauge(
            "helioslite_bulkhead_waiting", "Requests queued for capacity.", ["dependency"], registry=r
        )
        self.rate_limit_tokens = Gauge(
            "helioslite_rate_limit_tokens", "Tokens left in the bucket.", ["dependency"], registry=r
        )
        self.events_published_total = Counter(
            "helioslite_events_published_total", "Domain events published.", ["type"], registry=r
        )
        self.evaluation_passed = Gauge(
            "helioslite_evaluation_passed",
            "1 when the last offline evaluation met every threshold, 0 otherwise.",
            registry=r,
        )
        self.evaluation_last_run_timestamp = Gauge(
            "helioslite_evaluation_last_run_timestamp",
            "Unix time of the last completed evaluation. Alerting on its age is the "
            "only liveness signal the worker has, since it exposes no port.",
            registry=r,
        )
        self.evaluation_metric = Gauge(
            "helioslite_evaluation_metric",
            "Individual evaluation metric values, so quality is graphable over time.",
            ["metric"],
            registry=r,
        )

    def record_evaluation(self, metrics: Mapping[str, float], *, passed: bool, at: float) -> None:
        """Publish the outcome of an evaluation run.

        Kept on `Metrics` rather than inlined in the worker so the mapping from
        report to series is defined once, next to the gauges it writes.
        """
        self.evaluation_passed.set(1.0 if passed else 0.0)
        self.evaluation_last_run_timestamp.set(at)
        for name, value in metrics.items():
            self.evaluation_metric.labels(metric=name).set(value)

    def render(self) -> bytes:
        return generate_latest(self.registry)


#: The process-wide instance. A module-level singleton is acceptable here and
#: nowhere else: metrics are inherently global, and threading a registry
#: through every constructor would obscure the code without making anything
#: more testable — tests construct their own `Metrics`.
METRICS = Metrics()


def render_metrics() -> bytes:
    return METRICS.render()
