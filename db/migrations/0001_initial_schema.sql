-- HeliosLite initial schema.
--
-- Design notes that matter more than the DDL:
--
--   * `chunks` is LIST-partitioned by repository. A codebase index is read
--     almost exclusively within one repository at a time, so partitioning on
--     that boundary turns every query into a single-partition scan and makes
--     "forget this repository" an O(1) DETACH rather than a mass DELETE that
--     bloats the table.
--
--   * Each partition is further HASH sub-partitioned so a single very large
--     monorepo cannot become one unbounded partition that undoes the benefit.
--
--   * The outbox is how domain events survive a crash. Publishing to a bus
--     inside a transaction that later rolls back produces an event describing
--     something that never happened; writing the event to the same transaction
--     and relaying it afterwards cannot.

BEGIN;

CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- --------------------------------------------------------------------------
-- Repositories
-- --------------------------------------------------------------------------

CREATE TABLE repositories (
    name            TEXT PRIMARY KEY,
    revision        TEXT        NOT NULL DEFAULT 'HEAD',
    default_branch  TEXT        NOT NULL DEFAULT 'main',
    indexed_at      TIMESTAMPTZ,
    file_count      INTEGER     NOT NULL DEFAULT 0 CHECK (file_count >= 0),
    chunk_count     INTEGER     NOT NULL DEFAULT 0 CHECK (chunk_count >= 0),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- --------------------------------------------------------------------------
-- Chunks — partitioned by repository, sub-partitioned by hash of the id
-- --------------------------------------------------------------------------

CREATE TABLE chunks (
    id              TEXT        NOT NULL,
    repository      TEXT        NOT NULL,
    revision        TEXT        NOT NULL DEFAULT 'HEAD',
    path            TEXT        NOT NULL,
    language        TEXT        NOT NULL DEFAULT 'text',
    symbol          TEXT,
    start_line      INTEGER     NOT NULL CHECK (start_line >= 1),
    end_line        INTEGER     NOT NULL,
    content         TEXT        NOT NULL,
    token_count     INTEGER     NOT NULL DEFAULT 0 CHECK (token_count >= 0),
    tags            TEXT[]      NOT NULL DEFAULT '{}',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),

    -- A span that ends before it starts would produce a citation that cannot
    -- be opened. Enforced here because a citation is the product.
    CONSTRAINT chunks_span_ordered CHECK (end_line >= start_line),
    -- The partition key must be part of every unique constraint in Postgres.
    CONSTRAINT chunks_pkey PRIMARY KEY (repository, id)
) PARTITION BY LIST (repository);

-- The bundled demo repository, sub-partitioned four ways.
CREATE TABLE chunks_example_service
    PARTITION OF chunks FOR VALUES IN ('example-service')
    PARTITION BY HASH (id);

CREATE TABLE chunks_example_service_0 PARTITION OF chunks_example_service
    FOR VALUES WITH (MODULUS 4, REMAINDER 0);
CREATE TABLE chunks_example_service_1 PARTITION OF chunks_example_service
    FOR VALUES WITH (MODULUS 4, REMAINDER 1);
CREATE TABLE chunks_example_service_2 PARTITION OF chunks_example_service
    FOR VALUES WITH (MODULUS 4, REMAINDER 2);
CREATE TABLE chunks_example_service_3 PARTITION OF chunks_example_service
    FOR VALUES WITH (MODULUS 4, REMAINDER 3);

-- Anything not matching a declared repository lands here rather than erroring
-- on insert. An un-partitioned repository should degrade to "slower", never to
-- "rejected".
CREATE TABLE chunks_default PARTITION OF chunks DEFAULT;

CREATE INDEX chunks_repo_path_idx ON chunks (repository, path, start_line);
CREATE INDEX chunks_symbol_idx    ON chunks (repository, symbol) WHERE symbol IS NOT NULL;
-- Trigram index for the `grep` tool: substring search on a B-tree cannot use
-- an index at all.
CREATE INDEX chunks_content_trgm_idx ON chunks USING gin (content gin_trgm_ops);

-- --------------------------------------------------------------------------
-- Embeddings
--
-- Kept in their own table, keyed by the same partition column: vectors are
-- large, rewritten on every model change, and never needed by the lexical
-- path. Storing them inline would triple the size of every chunk scan.
-- --------------------------------------------------------------------------

CREATE TABLE chunk_embeddings (
    chunk_id    TEXT     NOT NULL,
    repository  TEXT     NOT NULL,
    model       TEXT     NOT NULL,
    dimensions  SMALLINT NOT NULL CHECK (dimensions > 0),
    embedding   BYTEA    NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT chunk_embeddings_pkey PRIMARY KEY (repository, chunk_id, model)
) PARTITION BY LIST (repository);

CREATE TABLE chunk_embeddings_example_service
    PARTITION OF chunk_embeddings FOR VALUES IN ('example-service');
CREATE TABLE chunk_embeddings_default PARTITION OF chunk_embeddings DEFAULT;

-- --------------------------------------------------------------------------
-- Answers — the audit trail
--
-- Range-partitioned by month. Answers are written once, read for a few weeks
-- while somebody investigates a complaint, then dropped. DROP PARTITION is
-- instant; DELETE of a month of rows is not.
-- --------------------------------------------------------------------------

CREATE TABLE answers (
    id              UUID        NOT NULL DEFAULT gen_random_uuid(),
    repository      TEXT        NOT NULL,
    question        TEXT        NOT NULL,
    answer          TEXT        NOT NULL,
    grounded        BOOLEAN     NOT NULL,
    refused         BOOLEAN     NOT NULL,
    supported_ratio REAL        NOT NULL CHECK (supported_ratio BETWEEN 0 AND 1),
    stop_reason     TEXT        NOT NULL,
    citations       JSONB       NOT NULL DEFAULT '[]',
    steps           JSONB       NOT NULL DEFAULT '[]',
    tokens          INTEGER     NOT NULL DEFAULT 0,
    model           TEXT        NOT NULL,
    correlation_id  TEXT,
    duration_ms     INTEGER     NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT answers_pkey PRIMARY KEY (created_at, id)
) PARTITION BY RANGE (created_at);

CREATE TABLE answers_2026_01 PARTITION OF answers
    FOR VALUES FROM ('2026-01-01') TO ('2026-02-01');
CREATE TABLE answers_2026_02 PARTITION OF answers
    FOR VALUES FROM ('2026-02-01') TO ('2026-03-01');
CREATE TABLE answers_2026_03 PARTITION OF answers
    FOR VALUES FROM ('2026-03-01') TO ('2026-04-01');
-- Without a default partition, an insert past the last declared month fails
-- outright — a scheduled outage waiting for whoever forgets to add the next.
CREATE TABLE answers_default PARTITION OF answers DEFAULT;

CREATE INDEX answers_repo_created_idx ON answers (repository, created_at DESC);
-- Partial index: the ungrounded answers are the ones anybody ever searches
-- for, and they are a small fraction of the table.
CREATE INDEX answers_ungrounded_idx ON answers (created_at DESC) WHERE NOT grounded;

-- --------------------------------------------------------------------------
-- Evaluation runs — the quality history
-- --------------------------------------------------------------------------

CREATE TABLE evaluation_runs (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    label       TEXT        NOT NULL,
    cases       INTEGER     NOT NULL CHECK (cases >= 0),
    passed      BOOLEAN     NOT NULL,
    failures    TEXT[]      NOT NULL DEFAULT '{}',
    metrics     JSONB       NOT NULL,
    git_sha     TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX evaluation_runs_created_idx ON evaluation_runs (created_at DESC);

-- --------------------------------------------------------------------------
-- Transactional outbox
-- --------------------------------------------------------------------------

CREATE TABLE outbox (
    id              BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    event_type      TEXT        NOT NULL,
    payload         JSONB       NOT NULL,
    correlation_id  TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    published_at    TIMESTAMPTZ,
    attempts        SMALLINT    NOT NULL DEFAULT 0
);

-- The relay only ever asks for unpublished rows, so the index only covers
-- them. A full index here would be almost entirely dead weight.
CREATE INDEX outbox_unpublished_idx ON outbox (created_at) WHERE published_at IS NULL;

COMMIT;
