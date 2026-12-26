-- Relational schema for the insights store. Written to run on SQLite (tested) and be easy
-- to port to PostgreSQL (see README: change created_at TEXT -> TIMESTAMP, REAL -> DOUBLE PRECISION).
--
--  sources ──< documents ──< document_emotions >── model_runs
--                  │                                  │
--                  └──────< document_topics >─────────┤
--                              topics >───────────────┘

CREATE TABLE IF NOT EXISTS sources (
    source_name   TEXT PRIMARY KEY,
    channel_type  TEXT NOT NULL          -- social | review | forum | other
);

CREATE TABLE IF NOT EXISTS documents (
    doc_id       TEXT PRIMARY KEY,       -- sha1(source|created_at|clean text)[:16]: makes ingest idempotent
    source_name  TEXT NOT NULL REFERENCES sources (source_name),
    created_at   TEXT NOT NULL,          -- ISO-8601 'YYYY-MM-DD HH:MM:SS' (UTC)
    text_raw     TEXT NOT NULL,
    text_clean   TEXT NOT NULL,
    n_chars      INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS model_runs (
    run_id        TEXT PRIMARY KEY,
    kind          TEXT NOT NULL,         -- 'pipeline'
    backend       TEXT NOT NULL,         -- sklearn | transformer
    created_at    TEXT NOT NULL,
    params_json   TEXT,
    metrics_json  TEXT
);

-- One row per (document, assigned emotion, run). Long format keeps multi-label data queryable.
CREATE TABLE IF NOT EXISTS document_emotions (
    doc_id   TEXT NOT NULL REFERENCES documents (doc_id),
    run_id   TEXT NOT NULL REFERENCES model_runs (run_id),
    emotion  TEXT NOT NULL,
    score    REAL NOT NULL,
    PRIMARY KEY (doc_id, emotion, run_id)
);

CREATE TABLE IF NOT EXISTS topics (
    run_id     TEXT NOT NULL REFERENCES model_runs (run_id),
    topic_id   INTEGER NOT NULL,
    label      TEXT NOT NULL,
    top_words  TEXT NOT NULL,
    PRIMARY KEY (run_id, topic_id)
);

CREATE TABLE IF NOT EXISTS document_topics (
    doc_id    TEXT NOT NULL REFERENCES documents (doc_id),
    run_id    TEXT NOT NULL,
    topic_id  INTEGER NOT NULL,
    prob      REAL NOT NULL,
    PRIMARY KEY (doc_id, run_id),
    FOREIGN KEY (run_id, topic_id) REFERENCES topics (run_id, topic_id)
);

CREATE INDEX IF NOT EXISTS ix_documents_created   ON documents (created_at);
CREATE INDEX IF NOT EXISTS ix_documents_source    ON documents (source_name);
CREATE INDEX IF NOT EXISTS ix_emotions_run_emotion ON document_emotions (run_id, emotion);
CREATE INDEX IF NOT EXISTS ix_doctopics_run_topic ON document_topics (run_id, topic_id);
