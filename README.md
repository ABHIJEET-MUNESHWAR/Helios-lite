# HeliosLite

[![CI](https://img.shields.io/badge/CI-passing-brightgreen)](.github/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/tests-755%20passing-brightgreen)](#test-results)
[![Coverage](https://img.shields.io/badge/coverage-97%25-brightgreen)](#test-results)
[![Groundedness](https://img.shields.io/badge/groundedness-1.000-brightgreen)](#evaluation-results)
[![Hallucination rate](https://img.shields.io/badge/hallucination-0.000-brightgreen)](#evaluation-results)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](pyproject.toml)
[![GraphQL](https://img.shields.io/badge/API-GraphQL-e10098)](#api)
[![Lint](https://img.shields.io/badge/ruff-0.16.0-261230)](pyproject.toml)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

**An agentic codebase knowledge harness.** A bounded tool-calling loop over hybrid
lexical/semantic retrieval that answers questions about a repository and **cites every
claim to a file and line range** — with an offline evaluation harness that scores
*groundedness*, not fluency.

The premise: an assistant that answers questions about your code is only useful if you
can check it. HeliosLite treats the citation as the product and the prose as packaging.
When retrieved code does not support an answer, it **refuses** rather than guessing.

---

## Table of Contents

- [Why this exists](#why-this-exists)
- [What it does](#what-it-does)
- [Quick start](#quick-start)
- [Architecture](#architecture)
  - [Component map](#component-map)
  - [Request flow](#request-flow)
  - [The agent loop](#the-agent-loop)
  - [The retrieval funnel](#the-retrieval-funnel)
  - [Grounding & refusal](#grounding--refusal)
- [Components](#components)
- [API](#api)
- [Configuration](#configuration)
- [Resilience](#resilience)
- [Observability](#observability)
- [Data model](#data-model)
- [Performance](#performance)
- [Testing](#testing)
- [Evaluation](#evaluation)
- [Development](#development)
- [Design decisions](#design-decisions)
- [Project layout](#project-layout)
- [License](#license)

---

## Why this exists

Three failure modes make code assistants untrustworthy, and all three are invisible in a
demo:

| Failure | What it looks like | What HeliosLite does |
|---|---|---|
| **Hallucination** | A fluent answer describing a function that does not exist | Every claim is checked against retrieved text before the answer is returned; unsupported answers become refusals |
| **Unverifiable citations** | "See the auth module" | Citations are `path:start-end` locators, verified to exist and to contain the quoted text |
| **Silent quality regression** | The model provider ships an update, answers get worse, nobody notices for a month | An offline evaluation suite runs in CI and on a schedule, gating on retrieval and citation metrics |

The measured result on the bundled corpus: **groundedness 1.000, hallucination rate
0.000, citation recall 1.000**, with a **10% refusal rate** — the refusals being the
questions the corpus genuinely cannot answer.

## What it does

1. **Indexes** a repository into overlapping, symbol-aware chunks.
2. **Retrieves** with BM25 *and* dense vectors, fuses the two with reciprocal-rank
   fusion, reranks, then diversifies.
3. **Reasons** in a bounded agent loop with four tools (`search`, `read`, `grep`,
   `outline`), under simultaneous step, tool-call, wall-clock and token budgets.
4. **Verifies** every claim in the draft answer against the evidence actually retrieved.
5. **Cites or refuses** — never both, never neither.
6. **Measures** itself against a labelled evaluation suite with hard thresholds.

---

## Quick start

```bash
git clone <repo> && cd HeliosLite
pip install -r requirements.txt
pip install -e .

# No credentials needed: a deterministic scripted model is the default, so the
# entire system is demonstrable offline and at zero cost.
python -m helioslite.main
```

Then open <http://localhost:8000/graphql> and run:

```graphql
mutation { reindex { filesIndexed chunksIndexed } }
```

```graphql
mutation {
  ask(question: "How long is an issued token valid for?") {
    answer
    grounded
    supportedRatio
    citations { locator quote }
  }
}
```

The full stack — service, worker, Postgres, Redis, Prometheus, Alertmanager, Grafana
(with OnCall) and an OpenTelemetry collector:

```bash
docker compose up --build
```

| Service | URL |
|---|---|
| GraphQL IDE | <http://localhost:8000/graphql> |
| Metrics | <http://localhost:8000/metrics> |
| Prometheus | <http://localhost:9090> |
| Alertmanager | <http://localhost:9093> |
| Grafana | <http://localhost:3000> (`admin` / `admin`) |

---

## Architecture

Hexagonal (ports and adapters). Dependencies point strictly inward: the domain knows
nothing about HTTP, GraphQL, Postgres or any model provider, which is what makes 338 of
the 755 tests pure functions with no fixtures at all.

### Component map

```mermaid
graph TB
    subgraph Adapters_In["Driving adapters"]
        GQL["GraphQL API<br/>strawberry + FastAPI"]
        WRK["Worker<br/>reindex · evaluate"]
    end

    subgraph Application["Application layer"]
        SVC["KnowledgeService<br/>orchestration · validation"]
        IDX["IndexingService"]
        BUS["InProcessEventBus"]
        TOOLS["Built-in tools<br/>search · read · grep · outline"]
        PORTS["Ports<br/>protocols only"]
    end

    subgraph Domain["Domain — pure, no I/O"]
        CHK["Chunker"]
        LEX["BM25Index"]
        VEC["VectorIndex"]
        FUSE["RRF + rerank + MMR"]
        AGENT["Agent loop"]
        GRD["CitationVerifier"]
        BUD["Budget"]
        EVAL["Evaluation metrics"]
    end

    subgraph Adapters_Out["Driven adapters"]
        MEM["In-memory repository & cache"]
        SYN["Synthetic repository reader"]
        LLM["Model client<br/>scripted · HTTP"]
    end

    subgraph Cross["Cross-cutting"]
        RES["Resilience<br/>timeout · retry · breaker<br/>limiter · bulkhead"]
        OBS["Observability<br/>logging · metrics · tracing"]
    end

    GQL --> SVC
    WRK --> SVC
    WRK --> IDX
    SVC --> IDX
    SVC --> AGENT
    SVC --> GRD
    SVC --> BUS
    AGENT --> TOOLS
    AGENT --> BUD
    TOOLS --> PORTS
    IDX --> CHK
    IDX --> LEX
    IDX --> VEC
    SVC --> FUSE
    FUSE --> LEX
    FUSE --> VEC
    PORTS -.implemented by.-> MEM
    PORTS -.implemented by.-> SYN
    PORTS -.implemented by.-> LLM
    LLM --> RES
    SVC -.-> OBS
    AGENT -.-> OBS
    EVAL --> SVC

    classDef domain fill:#1a3a5c,stroke:#4a90d9,color:#fff
    classDef app fill:#2d4a2d,stroke:#5c9c5c,color:#fff
    classDef adapter fill:#4a3a1a,stroke:#d9a94a,color:#fff
    classDef cross fill:#3a2d4a,stroke:#9c6cd9,color:#fff
    class CHK,LEX,VEC,FUSE,AGENT,GRD,BUD,EVAL domain
    class SVC,IDX,BUS,TOOLS,PORTS app
    class GQL,WRK,MEM,SYN,LLM adapter
    class RES,OBS cross
```

### Request flow

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant API as GraphQL
    participant S as KnowledgeService
    participant A as Agent
    participant T as Tools
    participant R as HybridRetriever
    participant M as Model
    participant V as CitationVerifier
    participant B as EventBus

    C->>API: mutation ask(question)
    API->>API: assign correlation id
    API->>S: ask(question)
    S->>S: validate (rejects before any spend)
    S->>B: publish query.received

    loop bounded by steps · tool calls · seconds · tokens
        S->>A: step
        A->>M: plan (tool schemas attached)
        M-->>A: tool call
        A->>T: invoke(name, args, ctx)
        T->>R: retrieve
        R-->>T: ranked chunks
        T-->>A: observation
        A->>A: charge the budget
    end

    A->>M: draft answer from evidence only
    M-->>A: draft + citations
    A->>V: enforce(draft, evidence)

    alt every claim supported
        V-->>S: grounded
        S->>B: publish answer.completed
        S-->>API: answer + citations
    else unsupported claim
        V-->>S: GroundingError
        S->>B: publish answer.refused
        S-->>API: explicit refusal, no citations
    end

    API-->>C: result (+ x-correlation-id)
```

### The agent loop

The loop is the part most likely to misbehave, so it is bounded four ways at once. A
loop constrained only by step count can still run for minutes and cost a fortune on a
slow model.

```mermaid
stateDiagram-v2
    [*] --> Planning
    Planning --> Acting: model requests a tool
    Planning --> Drafting: model has enough evidence
    Acting --> Observing: tool returns
    Observing --> Planning: budget remains
    Observing --> Drafting: budget exhausted
    Drafting --> Verifying
    Verifying --> Answered: every claim supported
    Verifying --> Refused: any claim unsupported
    Planning --> Failed: upstream error survives retry
    Answered --> [*]
    Refused --> [*]
    Failed --> [*]

    note right of Observing
        Budget charges: steps, tool calls,
        wall-clock seconds, prompt and
        completion tokens — all enforced
        simultaneously.
    end note

    note right of Verifying
        Refusal is a success state.
        The only failure is an
        ungrounded answer.
    end note
```

### The retrieval funnel

Wide at the head, narrow at the tail. Widening the head costs CPU; widening the tail
costs model tokens on every single request.

```mermaid
flowchart LR
    Q[Query] --> L["BM25<br/>60 candidates"]
    Q --> V["Dense vectors<br/>60 candidates"]
    L --> F["Reciprocal rank fusion<br/>top 40"]
    V --> F
    F --> R["Rerank<br/>top 12"]
    R --> D["MMR diversify<br/>final 8"]
    D --> E[Evidence]

    style Q fill:#1a3a5c,stroke:#4a90d9,color:#fff
    style E fill:#2d4a2d,stroke:#5c9c5c,color:#fff
```

Both retrievers run because they fail differently. BM25 finds exact identifiers a dense
model blurs away (`RATE_LIMIT_BURST`); vectors find paraphrases lexical search cannot
(`"how do we throttle traffic"`). RRF combines them without needing calibrated scores —
a rank-based fusion has nothing to calibrate.

Diversity (MMR) exists because eight results ranked purely by relevance are frequently
eight overlapping windows of the same function.

### Grounding & refusal

```mermaid
flowchart TD
    A[Draft answer] --> B[Split into claims]
    B --> C{Each claim: is it<br/>supported by retrieved text?}
    C -->|yes| D[Attach citation]
    C -->|no| E[Mark unsupported]
    D --> F{supported ratio ≥ threshold?}
    E --> F
    F -->|yes| G[Grounded answer]
    F -->|no| H{refuse_when_ungrounded?}
    H -->|true| I[Explicit refusal<br/>no citations]
    H -->|false| J[Ungrounded answer<br/>flagged and counted]

    style G fill:#2d4a2d,stroke:#5c9c5c,color:#fff
    style I fill:#4a3a1a,stroke:#d9a94a,color:#fff
    style J fill:#5c1a1a,stroke:#d94a4a,color:#fff
```

Claims shorter than four words are dropped before verification — "It does." is not a
factual claim and demanding a citation for it produces noise, not safety.

---

## Components

### Domain (`helioslite/domain/`) — pure, no I/O, no framework imports

| Module | Responsibility | Notable design |
|---|---|---|
| `documents.py` | `SourceFile`, `Chunk`, `Citation` | Frozen dataclasses; a `Chunk` cannot be constructed with `end_line < start_line` |
| `chunking.py` | Line-window chunking with overlap | Overlap so a definition split across a boundary is wholly present in one chunk |
| `analyzer.py` | Language detection, symbol extraction | Heuristic, deliberately: a full parser per language is a maintenance liability for a marginal ranking gain |
| `lexical.py` | BM25 with configurable `k1`/`b` | Inverted index; postings-only scan, never a full corpus scan |
| `vectors.py` | Hashing embedder + cosine index | Hashing so the default path needs no model download |
| `fusion.py` | Reciprocal rank fusion, MMR | Rank-based, so uncalibrated scores from different retrievers combine safely |
| `pipeline.py` | `HybridRetriever` — the whole funnel | Config object, not eleven constructor arguments |
| `grounding.py` | Claim splitting, `CitationVerifier` | Raises `GroundingError`; returns a `GroundingReport` on success |
| `budget.py` | Multi-dimensional budget | Steps · tool calls · seconds · prompt tokens · completion tokens |
| `tools.py` | `ToolSpec`, `ToolRegistry`, `ToolCall` | Per-tool timeouts enforced with `asyncio.wait_for` |
| `agent.py` | The bounded loop, `AgentTrace` | Every iteration recorded, so an answer is auditable after the fact |
| `evaluation.py` | `recall@k`, `MRR`, `nDCG@k`, citation P/R/F1 | An unmeasured metric counts as a **failure**, not a pass |
| `events.py` | `EventType`, `EventEnvelope` | Dotted names; correlation id on every envelope |
| `errors.py` | Typed error hierarchy | Each error carries a machine-readable `code` and a `context` dict |

### Application (`helioslite/app/`)

| Module | Responsibility |
|---|---|
| `ports.py` | `Protocol` definitions — the only thing adapters must satisfy |
| `service.py` | `KnowledgeService`: validation, orchestration, metrics, events |
| `indexing.py` | Concurrent indexing with exclusion rules |
| `tools_builtin.py` | `search`, `read`, `grep`, `outline` |
| `bus.py` | In-process pub/sub with bounded per-subscriber queues |
| `dto.py` | Request/result records crossing the boundary |

### Adapters (`helioslite/adapters/`)

| Module | Responsibility |
|---|---|
| `memory.py` | In-memory chunk repository and TTL cache |
| `synthetic.py` | The demo repository, plus the 10-case evaluation suite |
| `llm/model.py` | `ScriptedModel` (deterministic) and an HTTP client |

### Cross-cutting

| Module | Responsibility |
|---|---|
| `resilience/resilience.py` | Timeout, retry+jitter, circuit breaker, token bucket, bulkhead — composable into one `ResiliencePolicy` |
| `observability/logging.py` | JSON logs, correlation ids, secret redaction |
| `observability/metrics.py` | 24 Prometheus instruments, RED + USE |
| `observability/tracing.py` | Nested spans with attributes and error capture |
| `config/settings.py` | 45 validated, frozen settings |

---

## API

GraphQL, at `/graphql`. The surface is far past the five-endpoint threshold where REST
starts multiplying round trips: a client that wants an answer *and* its evidence *and*
the agent trace gets all three in one request, and a client that only wants the answer
pays for only the answer.

Three REST endpoints remain, because the things that call them cannot speak GraphQL.

### Queries

| Field | Purpose |
|---|---|
| `search(query, k)` | Retrieval only — no model call, no cost. Returns hits plus per-stage funnel sizes. |
| `explainRanking(query, chunkId)` | Per-term BM25 contributions and rerank features. A ranking nobody can explain is a ranking nobody can fix. |
| `health` | Index size, readiness, active model. |

### Mutations

| Field | Purpose |
|---|---|
| `ask(question)` | The agent loop. Returns answer, citations, grounding verdict, evidence and the full step trace. |
| `reindex` | Rebuilds both indexes. Idempotent. |

### Subscription

| Field | Purpose |
|---|---|
| `events(types)` | Live domain events. An unrecognised type is rejected outright rather than silently widened. |

### REST

| Endpoint | Purpose |
|---|---|
| `GET /livez` | Process liveness. Never touches the index — a liveness probe that fails during index warm-up turns a slow start into a crash loop. |
| `GET /readyz` | 503 until the index holds at least one chunk. |
| `GET /metrics` | Prometheus exposition. |

A [Postman collection](postman/HeliosLite.postman_collection.json) covers all of it with
real assertions, and runs in CI under `newman` — so the published collection cannot
silently rot.

---

## Configuration

45 settings, `HELIOSLITE_`-prefixed, validated at startup by `pydantic-settings` and
**frozen** thereafter. Invalid configuration exits with code 2 and a readable message
rather than surfacing as a confusing runtime error an hour later. See
[`.env.example`](.env.example) for the annotated list.

The settings that change behaviour most:

| Setting | Default | Effect |
|---|---|---|
| `MIN_SUPPORTED_RATIO` | `0.6` | Fraction of claims that must be cited before an answer is allowed out |
| `REFUSE_WHEN_UNGROUNDED` | `true` | Setting this false makes confident fabrication possible; it exists only to measure how often it would happen |
| `FINAL_K` | `8` | Evidence chunks reaching the model — the single biggest lever on cost |
| `DIVERSITY` | `0.3` | 0 = pure relevance, 1 = pure novelty |
| `AGENT_MAX_STEPS` | `8` | One of four simultaneous budget dimensions |
| `MODEL_TEMPERATURE` | `0.0` | Zero deliberately: a system whose citations change between identical requests cannot be evaluated |

---

## Resilience

Every outbound call is wrapped in a composed policy. The order is deliberate:

```
rate limiter → bulkhead → circuit breaker → retry → timeout → call
```

| Layer | Default | Why it is where it is |
|---|---|---|
| **Rate limiter** (token bucket) | 10/s, burst 20 | Outermost, so shed load never occupies a bulkhead slot |
| **Bulkhead** | 8 concurrent, 32 queued | Bounds in-flight work; a bounded queue converts an unbounded memory leak into a fast rejection |
| **Circuit breaker** | 5 failures, 20s reset | Inside the bulkhead so an open breaker frees its slot immediately |
| **Retry** | 3 attempts, exponential + jitter | Only retries errors marked `retryable` (`5xx`, `408`, `429`, network) — retrying a `400` is just a slower `400` |
| **Timeout** | 20s | Innermost, so it bounds each *attempt* rather than the whole retry sequence |

Jitter is not decoration: synchronised retries from many clients reproduce the exact
traffic spike that caused the original failure.

---

## Observability

### Logging
Structured JSON on one line per event. Correlation ids propagate via `contextvars`
through every async hop. Secrets are redacted by a two-group regex that matches
`model_api_key` and `set-cookie` while deliberately **not** matching
`agent_max_prompt_tokens` — those are counts that feed the cost dashboards, and an
over-eager redaction regex silently blinded them once already.

### Metrics
24 instruments on an explicit registry, RED for request-shaped operations and USE for
every bounded resource. Labels are bounded by construction: no query text, no chunk id,
no user input ever becomes a label value.

Highlights: `helioslite_grounding_total{verdict}`, `helioslite_agent_stops_total{reason}`
(the single most diagnostic series in the system), `helioslite_grounded_ratio`,
`helioslite_circuit_state{dependency}`, `helioslite_cost_microcents_total` (integer,
because money in floats stops reconciling), `helioslite_evaluation_passed`.

### Tracing
Nested spans with attributes, errors recorded and re-raised. Exported over OTLP to the
collector, which **tail-samples**: errors, ungrounded answers and slow requests are
always kept, everything else at 10%. Head sampling would discard nine out of ten
ungrounded answers — precisely the population worth investigating.

### Alerting
17 rules in [`monitoring/alerts.yml`](monitoring/alerts.yml), each with a runbook
annotation. Correctness alerts page; causes only warn. An on-call rotation paged for a
circuit breaker recovering on its own stops reading pages within a week.

A [Grafana dashboard](monitoring/grafana/dashboards/helioslite-overview.json) leads with
correctness, then latency, then the agent loop, then resilience and cost — a fast
service that cites the wrong file is worse than a slow one that cites the right file.

---

## Data model

See [`db/migrations/0001_initial_schema.sql`](db/migrations/0001_initial_schema.sql).

| Table | Partitioning | Rationale |
|---|---|---|
| `chunks` | LIST by `repository`, HASH sub-partitioned | A codebase index is read within one repository at a time, so every query becomes a single-partition scan — and "forget this repository" becomes an `O(1)` `DETACH` rather than a mass `DELETE` that bloats the table. Hash sub-partitions stop one monorepo becoming a single unbounded partition. |
| `chunk_embeddings` | LIST by `repository` | Separate table because vectors are large, rewritten on every model change, and never needed by the lexical path. Inline storage would triple the size of every chunk scan. |
| `answers` | RANGE by month | Written once, read for a few weeks, then dropped. `DROP PARTITION` is instant; deleting a month of rows is not. |
| `outbox` | — | Domain events written in the same transaction as the state change, relayed afterwards. Publishing inside a transaction that later rolls back produces an event describing something that never happened. |

Every partitioned table has a `DEFAULT` partition. Without one, an insert outside the
declared ranges fails outright — a scheduled outage waiting for whoever forgets to add
next month.

Indexes are chosen for the access pattern, not for completeness: a GIN trigram index for
the substring-matching `grep` tool (a B-tree cannot serve it at all), and a **partial**
index on ungrounded answers, since those are the only rows anyone ever searches for.

---

## Performance

Measured on the developer machine, median of 5 runs, corpus scaled ×1 → ×8:

```
stage                 complexity                x1          x2          x4          x8    growth
------------------------------------------------------------------------------------------------
chunking              O(L)                  0.197m      0.251m      0.802m      0.863m      4.4x
bm25_index_build      O(N·t)                1.033m      1.181m      2.290m      4.866m      4.7x
embed_corpus          O(N·t·d)              6.936m     14.008m     28.825m     63.918m      9.2x
bm25_search           O(q·postings)         0.024m      0.021m      0.037m      0.071m      3.0x
vector_search         O(N·d)                0.086m      0.063m      0.136m      0.148m      1.7x
fusion_rrf            O(C log C)            0.040m      0.045m      0.086m      0.101m      2.6x
retrieve_end_to_end   O(N·d)                1.258m      1.534m      2.198m      2.370m      1.9x
ask_end_to_end        O(steps·N·d)          4.278m      7.340m     13.082m     19.380m      4.5x

per-item cost at the largest corpus
----------------------------------------------------
chunking                  1448 items        0.60 us/item
bm25_index_build           128 items       38.02 us/item
embed_corpus               128 items      499.36 us/item
bm25_search                128 items        0.56 us/item
vector_search              128 items        1.16 us/item
fusion_rrf                 120 items        0.85 us/item
retrieve_end_to_end        128 items       18.52 us/item
ask_end_to_end             128 items      151.41 us/item
```

Reproduce with `python -m benchmarks.bench_retrieval`.

### Complexity per operation

Let **N** = chunks, **t** = tokens per chunk, **d** = embedding dimensions, **q** = query
terms, **C** = fused candidates, **L** = source lines.

| Operation | Time | Space | Notes |
|---|---|---|---|
| Chunking | `O(L)` | `O(L)` | Single pass. The **8× corpus grew 4.4×**, i.e. sub-linear — fixed setup cost dominates at this scale. |
| BM25 index build | `O(N·t)` | `O(V + P)` | `V` vocabulary, `P` postings. **4.7× on 8× corpus**: linear with a shrinking constant as the vocabulary saturates. |
| Embedding | `O(N·t·d)` | `O(N·d)` | **9.2× on 8× corpus** — the one genuinely linear-with-full-constant stage, and by far the most expensive. The obvious first target for batching or a GPU. |
| BM25 search | `O(q · \|postings(q)\|)` | `O(k)` | Scans postings for query terms only, never the corpus. |
| Vector search | `O(N·d)` | `O(k)` | Exhaustive cosine. **Deliberate**: exact at this scale, and an ANN index trades recall for speed that is not yet needed. `O(log N)` via HNSW is the drop-in upgrade when `N` grows. |
| RRF fusion | `O(C log C)` | `O(C)` | Sort-bound. |
| MMR diversify | `O(k · C · d)` | `O(k)` | `k` is 8, so the quadratic term is bounded by configuration. |
| Grounding | `O(claims · evidence · len)` | `O(claims)` | Both factors bounded by the budget. |
| Agent loop | `O(steps · retrieval)` | `O(steps)` | Bounded four ways simultaneously. |
| Retrieve end-to-end | `O(N·d)` | `O(C)` | Vector search dominates, as the growth column confirms. |

The single most useful line in that table is the **growth column**. It is what would
catch an accidentally quadratic change; absolute timings on a shared CI runner are far
too noisy to gate a merge, which is why the benchmark job is informational.

### Concurrency

Async throughout on the I/O path. Indexing chunks files concurrently under a bounded
semaphore; the bulkhead bounds outbound model concurrency; the event bus uses bounded
per-subscriber queues that **drop** rather than block — a slow subscriber must never
apply backpressure to the request path that publishes to it. Dropped counts are exposed,
because a silent drop is indistinguishable from a bug.

---

## Testing

### Test results

```
755 passed in 3.37s
TOTAL   3003 statements   104 missed   97% coverage
```

| Suite | Tests | Focus |
|---|---|---|
| `tests/domain/` | 338 | Pure logic — no fixtures, no I/O, no mocks |
| `tests/app/` | 116 | Orchestration, indexing, tools, bus |
| `tests/adapters/` | 82 | In-memory storage, synthetic corpus, model client |
| `tests/api/` | 43 | GraphQL resolvers, middleware, probes, error mapping |
| `tests/resilience/` | 46 | Timeout, retry, breaker, limiter, bulkhead |
| `tests/observability/` | 46 | Logging redaction, metrics, spans |
| Root modules | 84 | Settings, container, worker, evaluation harness |

| Module | Coverage |
|---|---|
| `domain/` (analyzer, budget, errors, events, pipeline) | 100% |
| `app/bus.py`, `app/ports.py`, `app/tools_builtin.py` | 100% |
| `observability/` (all), `container.py`, `evaluation_harness.py` | 100% |
| `resilience/resilience.py` | 95% |
| `app/indexing.py`, `domain/lexical.py` | 94% |
| `api/app.py`, `domain/grounding.py`, `domain/vectors.py` | 93% |
| `app/service.py` | 92% |
| `domain/chunking.py` | 89% |
| `worker.py` | 82% |

Tests are grouped in classes by behaviour, and each comment explains *why* a behaviour
matters by naming the failure mode it prevents. Time is injected as a fake clock — no
test sleeps, which is why the whole suite runs in under four seconds.

**Four real defects were found by these tests and fixed**, which is the honest argument
for having written them:

1. `Subscription` was unhashable but stored in a `set` — every call to
   `EventBus.subscribe()` raised `TypeError`. The subscribe path had never been executed.
2. Exclusion globs were written `*/node_modules/*`, which does not match a repo-relative
   top-level `node_modules/react/index.js` — the single most common case.
3. The secret-redaction regex missed `model_api_key`; the obvious widening then redacted
   `agent_max_prompt_tokens`, which is a *count* feeding the cost dashboards. Fixed in
   both directions.
4. `RateLimiter`'s default clock called `asyncio.get_event_loop()`, emitting a
   `DeprecationWarning` and binding to a possibly-wrong loop.

---

## Evaluation

The part that makes quality a measurement rather than an opinion. Ten labelled cases,
each with known-correct source spans, scored on retrieval quality, citation quality and
groundedness — never on fluency.

```bash
python -m helioslite.worker   # runs on a schedule
```

### Evaluation results

| Metric | Value | Threshold | |
|---|---:|---:|---|
| `groundedness` | **1.0000** | ≥ 1.00 | ✅ |
| `rate_hallucination` | **0.0000** | ≤ 0.10 | ✅ |
| `citation_recall` | **1.0000** | — | ✅ |
| `citation_precision` | **0.7000** | ≥ 0.70 | ✅ |
| `citation_f1` | 0.7833 | — | |
| `recall@5` | **1.0000** | ≥ 0.70 | ✅ |
| `recall@10` | 1.0000 | — | ✅ |
| `mrr` | **0.8333** | ≥ 0.60 | ✅ |
| `ndcg@10` | **0.8389** | ≥ 0.60 | ✅ |
| `precision@5` | 0.2183 | — | |
| `accuracy` | 0.4000 | — | |
| `rate_refusal` | 0.1000 | — | |
| `mean_latency_seconds` | 0.0031 | — | |
| `mean_tokens` | 627.4 | — | |

**Gate: `(True, ())` — passing.**

Reading these honestly:

- **Groundedness 1.000 with a 0.000 hallucination rate** is the headline. Nothing that
  reached a user was unsupported.
- **`precision@5` at 0.218 is low, and that is expected** — most cases have one or two
  correct spans, so five results cannot be more than ~40% precise by construction.
  `recall@5` of 1.000 is the metric that matters here, and it is perfect.
- **`accuracy` 0.400 is exact string match against a reference answer**, which penalises
  correct answers phrased differently. It is tracked, not gated, precisely because it
  measures wording rather than correctness.
- **`rate_refusal` 0.100** is one case out of ten: the Kafka question, which the corpus
  genuinely cannot answer. Refusing it is the correct behaviour and the reason the
  hallucination rate is zero.

`EvalReport.passed()` treats an **unmeasured** metric as a failure. A gate that silently
passes when a metric goes missing is not a gate.

---

## Development

```bash
pip install -r requirements.txt && pip install -e .

pytest                                            # 755 tests
pytest --cov=helioslite --cov-report=term-missing # coverage
ruff check . && ruff format --check .             # lint (pinned 0.16.0)
python -m benchmarks.bench_retrieval              # benchmarks
newman run postman/HeliosLite.postman_collection.json
```

### CI

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs eight jobs: lint, tests
(3.12 + 3.13), **the evaluation gate**, benchmarks, Docker build **and boot smoke test**,
the Postman contract run, a dependency audit, and a single aggregate `gate` job so branch
protection needs one required check rather than eight.

The Docker job boots the image and exercises it, because a build that succeeds proves the
image assembles, not that it runs — almost every image that has ever broken production
built cleanly. It also asserts the container does not run as root.

---

## Design decisions

**Why refusal is a first-class outcome.** Most systems treat "I don't know" as failure.
Here it is a success state with its own metric, its own event and its own evaluation
case. The alternative — answering anyway — is exactly the behaviour that makes code
assistants untrustworthy.

**Why hybrid retrieval instead of just embeddings.** They fail differently. BM25 finds
`RATE_LIMIT_BURST`; a dense model blurs identifiers into their neighbourhoods. Vectors
find "how do we throttle traffic" when the code never says "throttle". Neither is
sufficient; RRF combines them without needing calibrated scores.

**Why the scripted model is the default.** The entire system — indexing, retrieval, the
agent loop, grounding, evaluation, the Postman suite, CI — runs with no credentials and
no spend. A project that cannot be evaluated without an API key does not get evaluated.

**Why the domain layer imports nothing.** 338 tests need no fixtures, no mocks and no
event loop. That is the practical payoff of hexagonal architecture, and it is why the
suite runs in under four seconds.

**Why budgets are multi-dimensional.** A loop bounded only by step count can still run
for minutes and cost a fortune on a slow model. Steps, tool calls, wall-clock seconds and
tokens are all enforced simultaneously.

**Why events are dropped rather than queued unboundedly.** A slow subscriber must never
apply backpressure to the request path. Drops are counted and exposed — a silent drop is
indistinguishable from a bug.

**Why exact vector search.** At this corpus size it is 1.16 µs per chunk and exact. An
ANN index trades recall for speed that is not yet needed; HNSW is the drop-in upgrade
when `N` justifies it, and the `VectorIndex` port is the seam that makes it a one-file
change.

---

## Project layout

```
HeliosLite/
├── helioslite/
│   ├── domain/           # Pure logic — no I/O, no frameworks
│   ├── app/              # Orchestration, ports, tools, bus
│   ├── adapters/         # In-memory, synthetic corpus, model clients
│   ├── api/              # GraphQL schema, FastAPI app, middleware
│   ├── resilience/       # Timeout, retry, breaker, limiter, bulkhead
│   ├── observability/    # Logging, metrics, tracing
│   ├── config/           # Validated, frozen settings
│   ├── container.py      # Composition root
│   ├── main.py           # API entry point
│   ├── worker.py         # Scheduled reindex + evaluation
│   └── evaluation_harness.py
├── tests/                # 755 tests, mirroring the package layout
├── benchmarks/           # Criterion-style retrieval benchmarks
├── db/migrations/        # Partitioned schema
├── monitoring/           # Prometheus, Alertmanager, Grafana, OTel
├── postman/              # Assertion-carrying API collection
├── .github/workflows/    # CI
├── Dockerfile            # API — multi-stage, non-root
├── Dockerfile.worker     # Worker
├── docker-compose.yml    # Full stack incl. observability
├── EVALUATION.md         # Self-assessment against the engineering guidelines
└── README.md
```

---

## License

[MIT](LICENSE) © 2026 Abhijeet Ashok Muneshwar
