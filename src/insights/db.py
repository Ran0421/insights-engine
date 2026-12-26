"""Database access (SQLAlchemy Core). SQLite by default; set DB_URL for Postgres/RDS."""
import hashlib
import math
from pathlib import Path

from sqlalchemy import create_engine, event, text

from .config import DB_URL, SQL_DIR


def get_engine(url=None):
    url = url or DB_URL
    if url.startswith("sqlite:///"):
        Path(url.replace("sqlite:///", "", 1)).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(url, future=True)
    if url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _sqlite_funcs(dbapi_conn, _record):  # SQRT is not guaranteed in every SQLite build
            dbapi_conn.create_function("sqrt", 1, lambda x: None if x is None else math.sqrt(max(x, 0.0)))
    return engine


def init_db(engine):
    ddl = (SQL_DIR / "schema.sql").read_text()
    no_comments = "\n".join(line.split("--")[0] for line in ddl.splitlines())  # DDL has no '--' in strings
    stmts = [s.strip() for s in no_comments.split(";") if s.strip()]
    with engine.begin() as conn:
        for s in stmts:
            conn.exec_driver_sql(s)  # raw DDL: skip SQLAlchemy's :name bind-parameter parsing


def make_doc_id(source: str, created_at: str, text_clean: str) -> str:
    return hashlib.sha1(f"{source}|{created_at}|{text_clean}".encode("utf-8")).hexdigest()[:16]


def insert_many(conn, sql: str, rows: list, chunk: int = 5000) -> int:
    """Executemany in chunks; returns rows actually inserted (conflicts that were skipped are not counted)."""
    inserted = 0
    for i in range(0, len(rows), chunk):
        res = conn.execute(text(sql), rows[i:i + chunk])
        inserted += max(res.rowcount, 0)
    return inserted


INSERT_SOURCE = "INSERT INTO sources (source_name, channel_type) VALUES (:source_name, :channel_type) ON CONFLICT DO NOTHING"
INSERT_DOC = (
    "INSERT INTO documents (doc_id, source_name, created_at, text_raw, text_clean, n_chars) "
    "VALUES (:doc_id, :source_name, :created_at, :text_raw, :text_clean, :n_chars) ON CONFLICT DO NOTHING"
)
INSERT_EMOTION = (
    "INSERT INTO document_emotions (doc_id, run_id, emotion, score) "
    "VALUES (:doc_id, :run_id, :emotion, :score) ON CONFLICT DO NOTHING"
)
INSERT_TOPIC = (
    "INSERT INTO topics (run_id, topic_id, label, top_words) "
    "VALUES (:run_id, :topic_id, :label, :top_words) ON CONFLICT DO NOTHING"
)
INSERT_DOC_TOPIC = (
    "INSERT INTO document_topics (doc_id, run_id, topic_id, prob) "
    "VALUES (:doc_id, :run_id, :topic_id, :prob) ON CONFLICT DO NOTHING"
)
