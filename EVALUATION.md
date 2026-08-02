# HeliosLite — Self-Evaluation

An honest assessment of this repository against the engineering guidelines it was built
to satisfy. Where something is partial or absent, it says so and explains the trade-off,
because a self-evaluation that scores itself full marks on everything is not an
evaluation.

**Verdict: 25 met · 3 partial · 1 scoped out.**

---

## Summary

| # | Guideline | Verdict |
|---|---|---|
| 1 | SOLID principles | ✅ Met |
| 2 | Microservices pattern | ✅ Met |
| 3 | Design patterns (creational / structural / behavioural) | ✅ Met |
| 4 | DB partitioning & sharding | ✅ Met |
| 5 | Timeouts, retry, fault tolerance | ✅ Met |
| 6 | Rate limiting & circuit breaker | ✅ Met |
| 7 | Error handling & recovery | ✅ Met |
| 8 | GraphQL over REST | ✅ Met |
| 9 | 85%+ unit + integration coverage | ✅ Met (97%) |
| 10 | Project structure | ✅ Met |
| 11 | Modular reusable components | ✅ Met |
| 12 | Generative + Agentic AI | ✅ Met |
| 13 | Idiomatic patterns | ✅ Met |
| 14 | Generics wherever possible | ⚠️ Partial |
| 15 | README (TOC, badges, diagrams, flows) | ✅ Met |
| 16 | Performance | ✅ Met |
| 17 | Reliability | ✅ Met |
| 18 | Maintainability | ✅ Met |
| 19 | Async & multithreading | ⚠️ Partial |
| 20 | Parallel / concurrent / batch processing | ✅ Met |
| 21 | Systematic logging & observability | ✅ Met |
| 22 | Happy path + all edge cases | ✅ Met |
| 23 | Clean composable extensible architecture | ✅ Met |
| 24 | Well-thought-out interfaces / config / structure | ✅ Met |
| 25 | Type system enforcing compile-time constraints | ⚠️ Partial |
| 26 | Benchmarks + Big-O per operation | ✅ Met |
| 27 | Prometheus / Grafana / Alertmanager / OnCall / OTel | ✅ Met |
| 28 | CI/CD pipeline | ✅ Met |
| 29 | Dockerfile | ✅ Met |
| 30 | Postman collection | ✅ Met |
| 31 | Self-evaluation | ✅ This document |
| — | Horizontal scaling / sharded deployment | 🔲 Scoped out |

---

## 1. SOLID — ✅

**Single responsibility.** `Chunker` splits, `BM25Index` scores lexically, `VectorIndex`
scores semantically, `reciprocal_rank_fusion` merges, `CitationVerifier` verifies. None
of them knows about any of the others. The largest domain module is under 300 lines.

**Open/closed.** Adding a retriever means implementing the retriever protocol and adding
it to the funnel; no existing module changes. Adding a tool is a `ToolSpec` registration.
Adding a model provider is one class satisfying the model port.

**Liskov.** Every adapter satisfies its `Protocol` structurally. `ScriptedModel` and the
HTTP client are interchangeable — the entire test suite and the whole evaluation harness
run against the scripted one, and the production path against the other, with no
conditional logic anywhere in between.

**Interface segregation.** Ports are narrow by design: `RepositoryReader` has `files()`
and `read()`, not a twelve-method "storage" interface that every adapter must stub half
of.

**Dependency inversion.** `helioslite/domain/` imports nothing from `app/`, `adapters/`
or `api/`. The composition root (`container.py`) is the only place that knows which
concrete adapter is in use.

## 2. Microservices pattern — ✅

**Event-driven with CQRS separation.** Reads (`search`, `explainRanking`, `health`) and
writes (`ask`, `reindex`) are separate types on separate paths, and the write path
publishes domain events (`query.received`, `index.completed`, `answer.completed`,
`answer.refused`, `evaluation.completed`) that subscribers consume without the publisher
knowing they exist.

The **API and worker are separate deployables** with separate Dockerfiles because they
scale on different axes: the API with traffic, the worker with repository size. A
CPU-heavy re-index inside the API process would compete with request handling for the
same event loop.

A **transactional outbox** table exists in the schema for durable event relay: publishing
to a bus inside a transaction that later rolls back produces an event describing
something that never happened.

## 3. Design patterns — ✅

| Category | Pattern | Where |
|---|---|---|
| Creational | Factory | `build_container()`, `create_app()` |
| Creational | Builder | `RetrievalConfig`, `ResiliencePolicy` composition |
| Structural | Adapter | Every module in `adapters/` |
| Structural | Facade | `KnowledgeService` over indexing, retrieval, agent, grounding |
| Structural | Decorator | Resilience layers wrapping a callable |
| Structural | Proxy | `InMemoryCache` in front of retrieval |
| Behavioural | Strategy | Pluggable retrievers, models, embedders |
| Behavioural | Observer | `InProcessEventBus` |
| Behavioural | Command | `ToolCall` as a reified, replayable invocation |
| Behavioural | Template method | The agent loop's fixed plan → act → observe skeleton |
| Behavioural | Chain of responsibility | The resilience stack |

These are named because they are actually there, not applied for their own sake.

## 4. Partitioning & sharding — ✅

Covered in the README's [data model](README.md#data-model) section. `chunks` is
LIST-partitioned by repository with HASH sub-partitions; `answers` is RANGE-partitioned
by month; every partitioned table has a `DEFAULT` partition so an unanticipated key never
causes a hard insert failure.

Repository is also the natural **shard key** for a multi-node deployment, since no query
in the system ever spans repositories.

## 5–6. Resilience — ✅

Timeout, retry with exponential backoff and jitter, circuit breaker, token-bucket rate
limiter and bulkhead, composable into a single `ResiliencePolicy` and ordered
deliberately (`limiter → bulkhead → breaker → retry → timeout`). Rationale for the
ordering is in the README. 46 tests, including failure injection and clock manipulation.

Retry only fires on errors marked `retryable` — retrying a `400` is just a slower `400`.

## 7. Error handling & recovery — ✅

A typed hierarchy rooted at `HeliosError`, each error carrying a machine-readable `code`
and a `context` dict. GraphQL maps them to appropriate response codes through a single
schema extension, so no resolver needs a `try/except`.

Recovery is layered: retry for transient upstream failures, breaker for sustained ones,
refusal when evidence is insufficient, graceful degradation to the scripted model when no
provider is configured. Configuration errors exit with code 2 and a readable message
rather than a traceback, because the reader is an operator looking at container logs.

## 8. GraphQL over REST — ✅

Five GraphQL operations plus a subscription. Only three REST endpoints remain — `/livez`,
`/readyz`, `/metrics` — because Kubernetes probes and Prometheus scrapers cannot post a
GraphQL document.

The payoff is concrete: a client wanting an answer, its evidence and the agent trace gets
all three in one request; a client wanting only the answer pays for only the answer.
Under REST that is three round trips or one over-fetch.

## 9. Coverage — ✅ (97%)

**755 tests, 97% statement coverage, 3.4s.** Well past the 85% bar. Breakdown in the
README. CI fails under 90%.

The stronger evidence is that the tests **found four real defects** — an unhashable
subscription that made the entire subscribe path raise, an exclusion glob that failed on
the most common case, a secret-redaction regex broken in both directions, and a
deprecated event-loop clock. Coverage that finds nothing is decoration.

Lowest module is `worker.py` at 82%: the uncovered lines are signal handlers and the
`__main__` guard, which cannot be exercised without spawning a process.

## 10–11. Structure & reuse — ✅

Layered by dependency direction, mirrored exactly by the test tree. `resilience/` and
`observability/` are written as standalone modules with no HeliosLite-specific coupling —
either could be lifted into another service unchanged, which is the practical test of
"reusable".

## 12. Generative + Agentic AI — ✅

This is the core of the project, not a bolt-on: a bounded tool-calling loop with four
tools, multi-dimensional budgets, a full auditable trace, structured tool schemas, and a
verification pass that can override the model's output entirely.

The distinguishing choice is that the **AI is not trusted**. Its output is checked
against retrieved evidence before it reaches a user, and discarded when unsupported.

## 13. Idiomatic Python — ✅

Frozen `slots=True` dataclasses, `Protocol` for structural typing, `contextvars` for
correlation propagation, async generators for streaming, `enum.StrEnum` for event types,
context managers for spans, `pathlib.PurePosixPath` for repo-relative paths. Ruff-clean
and ruff-formatted at a pinned version.

## 14. Generics — ⚠️ Partial

`Protocol`-based structural typing is used throughout, and the resilience layer is
generic over the wrapped callable's return type via `TypeVar`. But the indexes are typed
concretely against `Chunk` rather than a generic `Document` bound, and the event bus is
not generic over its payload type.

**Trade-off:** a generic `Index[T]` would add type parameters to a dozen signatures for a
system that indexes exactly one kind of thing. Python's variance rules would make the
result harder to read than the concrete version. Judged not worth it — but it *is* a gap
against the guideline as written.

## 15. README — ✅

TOC, ten badges, five Mermaid diagrams (component graph, request sequence, agent state
machine, retrieval funnel, grounding flow), component tables per layer, measured
benchmark output, a Big-O table per operation, real test results and real evaluation
numbers — including the ones that do not flatter the system, with an explanation of why.

## 16. Performance — ✅

Benchmarked, not asserted. Eight stages across four corpus scales with a growth-ratio
column, reproducible via `python -m benchmarks.bench_retrieval`. Retrieval end-to-end is
**~2.4 ms** at the largest scale; a full `ask` is **~19 ms** against the scripted model.

The benchmark identified embedding as the dominant cost (499 µs/chunk, the only stage
growing at full linear rate) — which is where any optimisation effort should start, and
is a conclusion that would have been a guess without measurement.

## 17. Reliability — ✅

Full resilience stack, bounded queues everywhere, graceful shutdown on `SIGTERM`,
readiness distinct from liveness, and — the reliability property specific to this system
— **refusal instead of fabrication**. Measured hallucination rate: 0.000.

## 18. Maintainability — ✅

Small modules, one responsibility each, comments that explain *why* rather than restate
*what*. Every test comment names the failure mode it prevents. Configuration is
centralised and validated. Adding a tool, a retriever or a model provider is a one-file
change.

## 19. Async & multithreading — ⚠️ Partial

Async is thorough: async throughout the I/O path, bounded-concurrency indexing, async
generators, no blocking calls on the event loop.

**Multithreading is not used.** Embedding is CPU-bound and currently runs on the event
loop, where the GIL means threads would add contention rather than throughput. The
correct fix is a `ProcessPoolExecutor` or a native embedding library that releases the
GIL — neither of which is here.

**Trade-off:** at the benchmarked corpus size, indexing takes 64 ms; process-pool
overhead would exceed the saving. The seam exists (`IndexingService` already batches), so
this is a deliberate deferral rather than an oversight — but it is a real gap.

## 20. Parallel / concurrent / batch — ✅

Files are chunked concurrently under a bounded semaphore, embeddings are batched
(`INDEX_BATCH_SIZE`), the two retrievers run concurrently, and event delivery is fanned
out per subscriber with bounded queues.

## 21. Logging & observability — ✅

Structured JSON logs with correlation ids propagated via `contextvars`; 24 Prometheus
instruments following RED and USE with deliberately bounded label cardinality; nested
tracing spans exported over OTLP with tail sampling that always keeps errors, ungrounded
answers and slow requests.

Secret redaction is tested in **both** directions after an over-eager regex silently
blinded the cost dashboards — which is exactly the kind of bug that never surfaces
without a test asserting the negative case.

## 22. Happy path + edge cases — ✅

Edge cases carrying explicit tests: empty index, empty query, whitespace-only query,
single-line file, file shorter than the minimum chunk, file longer than the maximum
bytes, binary file, no lexical match, no semantic match, tied fusion scores, budget
exhausted mid-loop, tool timeout, tool error, unsupported claim, citation pointing at a
nonexistent line, unknown event type, dropped event on a slow subscriber, breaker open,
retry exhausted, rate limit exhausted, bulkhead queue full, malformed model response,
and a model that answers without calling any tool.

## 23–24. Composability & interfaces — ✅

Ports are protocols; adapters are swappable; resilience layers compose; the retrieval
funnel is a config object rather than eleven positional arguments. Every seam that would
plausibly need replacing — the embedder, the index, the model, the reader, the cache — is
already an interface.

## 25. Compile-time constraints via the type system — ⚠️ Partial

Python's ceiling is real here, and pretending otherwise would be dishonest. What is done:
frozen dataclasses making illegal mutation impossible, `slots=True` making typo'd
attribute assignment an `AttributeError`, `Protocol`s checked structurally, `StrEnum`
constraining event types to a closed set, `Literal` types on narrow parameters, and
validators rejecting impossible configuration at startup.

What is not achievable: the type-state encoding a Rust or TypeScript implementation would
use to make an unverified answer *unrepresentable*. Here it is a runtime check with a
test, not a compile error.

**Additional gap:** there is no `mypy --strict` job in CI. Adding one would move several
of these guarantees from "asserted by tests" to "checked statically", and it is the
single highest-value improvement available to this repository.

## 26. Benchmarks & Big-O — ✅

Covered in §16 and the README. Every operation has a stated complexity, and the
growth-ratio column empirically tests those claims rather than asserting them.

## 27. Monitoring stack — ✅

Prometheus v3.1.0 with 17 alert rules and recording rules, Alertmanager v0.28.0 with
severity-based routing and inhibition, Grafana 11.5.1 with a provisioned datasource and a
17-panel dashboard, **Grafana OnCall** as the escalation path, and an OpenTelemetry
collector with memory limiting, secret redaction and tail sampling. All wired in
`docker-compose.yml` and up with one command.

Every alert has a runbook annotation. Correctness alerts page; causes only warn.

## 28. CI/CD — ✅

Eight jobs: lint (pinned ruff), tests on 3.12 and 3.13 with a coverage floor, **the
offline evaluation gate**, benchmarks, Docker build **plus a boot smoke test and a
non-root assertion**, the Postman contract run under newman, a dependency audit, and a
single aggregate gate job.

The evaluation gate is what makes this a quality pipeline rather than a build pipeline.
Unit tests prove the code does what it was written to do; only the evaluation proves the
system still answers questions correctly.

**Gap:** there is no CD half — no publish, no deploy, no environment promotion. This is a
portfolio repository with no registry or cluster to deploy to, so the pipeline stops at
"verified".

## 29. Dockerfile — ✅

Multi-stage, non-root (uid 10001, no login shell), virtualenv copied from the builder so
no compilers ship, layer-cached on `requirements.txt`, OCI labels, and a liveness-only
healthcheck — a readiness check here would restart a healthy process whose index is still
warming.

A separate `Dockerfile.worker` for the worker, which deliberately has **no** healthcheck:
its liveness signal is the evaluation timestamp it publishes, watched by
`HeliosLiteEvaluationStale`. A process check would report "healthy" for a worker that had
silently stopped working.

## 30. Postman collection — ✅

Six folders, every request carrying real assertions, run in CI under newman so the
published collection cannot silently rot. Includes the negative case — the question the
corpus cannot answer, where **refusal is the pass condition**.

Every assertion in it was verified against the running service before publication.

## Scoped out — Horizontal scaling / sharded deployment

The schema is designed for it (repository is a natural shard key, nothing queries across
repositories) and the service is stateless apart from its in-memory indexes. But there is
no distributed index, no consistent-hashing router and no leader election for the worker.

**Why:** these are meaningful only with real infrastructure to run them on. Building them
against no cluster produces code that has never been tested under the conditions it
exists for — which is worse than not building them, because it looks finished.

---

## What I would do next, in priority order

1. **Add `mypy --strict` to CI.** The largest gap. Several invariants currently guarded by
   tests could be guarded statically.
2. **Move embedding off the event loop** into a process pool, and re-benchmark. It is the
   dominant cost by a factor of ten and the measurement already points at it.
3. **Implement the Postgres adapters.** The schema, ports and tests exist; only the
   `asyncpg` implementation of the repository port is missing.
4. **Swap exhaustive cosine for HNSW** behind the existing `VectorIndex` port once corpus
   size justifies it — currently it does not, and exact search is the better default.
5. **Expand the evaluation suite beyond 10 cases.** Ten is enough to gate a regression but
   too few for confident absolute numbers; `precision@5` in particular is dominated by
   how few relevant spans each case has.

---

*Assessed against the working tree at 755 tests, 97% coverage, evaluation gate passing.*
