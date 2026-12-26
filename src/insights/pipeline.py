"""Batch pipeline: ingest -> clean -> dedupe -> emotions -> topics -> SQL store -> report.

    python -m insights.pipeline --n-synthetic 5000                      # offline demo
    python -m insights.pipeline --input reviews.csv --n-topics 10        # real data (text,source,created_at)

Input is streamed in chunks, so memory use is bounded by --chunk-size, not corpus size.
"""
import argparse
import json
import time
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sqlalchemy import text

from .config import DB_URL, MODEL_DIR, NEGATIVE_EMOTIONS
from .data import clean_text, synthetic_corpus
from .db import (INSERT_DOC, INSERT_DOC_TOPIC, INSERT_EMOTION, INSERT_SOURCE, INSERT_TOPIC,
                 get_engine, init_db, insert_many, make_doc_id)
from .queries import run_query
from .registry import load_model
from .topics import TopicModel, topic_diversity

INFER_BATCH = 256


def iter_input(path, chunk_size, n_synthetic, seed):
    if path:
        yield from pd.read_csv(path, chunksize=chunk_size)
    else:
        df = synthetic_corpus(n_synthetic, seed=seed)
        for i in range(0, len(df), chunk_size):
            yield df.iloc[i:i + chunk_size]


def prepare_chunk(df: pd.DataFrame):
    """Validate, clean and dedupe one chunk. Returns (clean_df, stats)."""
    if "text" not in df.columns:
        raise ValueError("input needs a `text` column (optional: `source`, `created_at`)")
    df = df.copy()
    n_in = len(df)
    if "source" in df.columns:
        df["source"] = df["source"].fillna("unknown").astype(str)
    else:
        df["source"] = "unknown"
    if "created_at" in df.columns:
        ts = pd.to_datetime(df["created_at"], errors="coerce")
    else:
        ts = pd.Series(pd.Timestamp.now(), index=df.index)
    df["created_at"] = ts.dt.strftime("%Y-%m-%d %H:%M:%S")
    df = df[df["created_at"].notna()]
    n_after_ts = len(df)
    df["text_raw"] = df["text"].map(lambda s: "" if pd.isna(s) else str(s)[:5000])
    df["text_clean"] = df["text"].map(clean_text)
    df = df[df["text_clean"].str.len() > 0]
    n_after_empty = len(df)
    df["doc_id"] = [make_doc_id(s, c, t) for s, c, t in zip(df["source"], df["created_at"], df["text_clean"])]
    df = df.drop_duplicates("doc_id")
    return df, {"in": n_in, "dropped_invalid_or_empty": n_in - n_after_empty,
                "dropped_duplicates": n_after_empty - len(df), "kept": len(df)}


def predict_in_batches(model, texts):
    out = []
    for i in range(0, len(texts), INFER_BATCH):
        out.extend(model.predict(texts[i:i + INFER_BATCH]))
    return out


def run_pipeline(input_path=None, n_synthetic=3000, model_dir=None, db_url=None, n_topics=8,
                 chunk_size=5000, max_topic_fit_docs=20000, seed=7) -> dict:
    t0 = time.time()
    model = load_model(model_dir or MODEL_DIR)
    engine = get_engine(db_url or DB_URL)
    init_db(engine)
    run_id = uuid.uuid4().hex[:12]
    rng = np.random.default_rng(seed)

    with engine.begin() as conn:
        conn.execute(text(
            "INSERT INTO model_runs (run_id, kind, backend, created_at, params_json) "
            "VALUES (:r, 'pipeline', :b, :t, :p)"),
            {"r": run_id, "b": model.backend, "t": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
             "p": json.dumps({"input": str(input_path) if input_path else f"synthetic:{n_synthetic}",
                              "n_topics": n_topics, "chunk_size": chunk_size})})

    # kept = rows that survived cleaning/in-chunk dedupe; new_documents = rows actually inserted
    # (kept - new_documents = documents already in the DB, e.g. duplicates across chunks or earlier runs)
    totals = {"in": 0, "dropped_invalid_or_empty": 0, "dropped_duplicates": 0, "kept": 0,
              "new_documents": 0, "emotion_rows": 0}
    topic_pool: list = []

    # ---- pass 1: ingest + emotions, one chunk at a time
    for chunk in iter_input(input_path, chunk_size, n_synthetic, seed):
        df, stats = prepare_chunk(chunk)
        for k in ("in", "dropped_invalid_or_empty", "dropped_duplicates", "kept"):
            totals[k] += stats[k]
        if df.empty:
            continue
        preds = predict_in_batches(model, df["text_clean"].tolist())
        emo_rows = [{"doc_id": d, "run_id": run_id, "emotion": e["label"], "score": e["score"]}
                    for d, p in zip(df["doc_id"], preds) for e in p["emotions"]]
        with engine.begin() as conn:
            insert_many(conn, INSERT_SOURCE, [{"source_name": s, "channel_type": "other"} for s in df["source"].unique()])
            totals["new_documents"] += insert_many(conn, INSERT_DOC, [
                {"doc_id": r.doc_id, "source_name": r.source, "created_at": r.created_at,
                 "text_raw": r.text_raw, "text_clean": r.text_clean, "n_chars": len(r.text_clean)}
                for r in df.itertuples()])
            totals["emotion_rows"] += insert_many(conn, INSERT_EMOTION, emo_rows)
        topic_pool.extend(df["text_clean"].tolist())
        if len(topic_pool) > max_topic_fit_docs:  # bounded sample for fitting the topic model
            keep = rng.choice(len(topic_pool), max_topic_fit_docs, replace=False)
            topic_pool = [topic_pool[i] for i in keep]

    # ---- pass 2: fit topics on the sample, then assign every document via keyset pagination
    diversity = None
    if len(topic_pool) >= max(50, n_topics * 5):
        tm = TopicModel.fit(topic_pool, n_topics=n_topics)
        words, labels = tm.top_words(), tm.labels()
        diversity = topic_diversity(words)
        with engine.begin() as conn:
            insert_many(conn, INSERT_TOPIC, [
                {"run_id": run_id, "topic_id": int(k), "label": labels[k], "top_words": ", ".join(words[k])}
                for k in words])
        last = ""
        page_sql = text(
            "SELECT d.doc_id, d.text_clean FROM documents d WHERE d.doc_id > :last AND EXISTS "
            "(SELECT 1 FROM document_emotions e WHERE e.doc_id = d.doc_id AND e.run_id = :run_id) "
            "ORDER BY d.doc_id LIMIT :n")
        while True:
            with engine.connect() as conn:  # short-lived read so writes below never wait on a read lock
                page = pd.read_sql_query(page_sql, conn, params={"last": last, "run_id": run_id, "n": chunk_size})
            if page.empty:
                break
            tid, prob = tm.transform(page["text_clean"])
            with engine.begin() as conn:
                insert_many(conn, INSERT_DOC_TOPIC, [
                    {"doc_id": d, "run_id": run_id, "topic_id": int(t), "prob": float(p)}
                    for d, t, p in zip(page["doc_id"], tid, prob)])
            last = page["doc_id"].iloc[-1]

    elapsed = time.time() - t0
    result = {"run_id": run_id, **totals, "topic_diversity": diversity, "seconds": round(elapsed, 2),
              "docs_per_sec": round(totals["kept"] / elapsed, 1) if elapsed else None}
    with engine.begin() as conn:
        conn.execute(text("UPDATE model_runs SET metrics_json = :m WHERE run_id = :r"),
                     {"m": json.dumps(result), "r": run_id})
    result["engine"] = engine
    return result


def print_report(engine, run_id):
    pd.set_option("display.width", 140)
    print("\n== Emotion spikes (z-score vs trailing 14 days) ==")
    print(run_query(engine, "emotion_spikes", run_id=run_id, z_min=3.0, limit=8).to_string(index=False))
    print("\n== Topics most associated with negative emotions ==")
    print(run_query(engine, "negative_driver_topics", run_id=run_id, neg=list(NEGATIVE_EMOTIONS), min_docs=20).to_string(index=False))
    print("\n== Top emotion co-occurrences ==")
    print(run_query(engine, "emotion_cooccurrence", run_id=run_id, limit=6).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None, help="CSV with text[,source,created_at]; omit for synthetic")
    ap.add_argument("--n-synthetic", type=int, default=3000)
    ap.add_argument("--model-dir", default=str(MODEL_DIR))
    ap.add_argument("--db", default=DB_URL)
    ap.add_argument("--n-topics", type=int, default=8)
    ap.add_argument("--chunk-size", type=int, default=5000)
    a = ap.parse_args()
    res = run_pipeline(a.input, a.n_synthetic, a.model_dir, a.db, a.n_topics, a.chunk_size)
    engine = res.pop("engine")
    print(json.dumps(res, indent=2))
    print_report(engine, res["run_id"])


if __name__ == "__main__":
    main()
