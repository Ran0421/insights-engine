import pandas as pd
from sqlalchemy import text

from insights.config import NEGATIVE_EMOTIONS
from insights.db import get_engine
from insights.pipeline import prepare_chunk, run_pipeline
from insights.queries import load_queries, run_query


def test_prepare_chunk_drops_empty_and_duplicates():
    df = pd.DataFrame({
        "text": ["great phone", "great phone", "", None, "bad battery"],
        "source": ["x", "x", "x", "x", "x"],
        "created_at": ["2026-10-01 10:00:00"] * 2 + ["2026-10-01 11:00:00"] * 3,
    })
    out, stats = prepare_chunk(df)
    assert stats["kept"] == 2 and stats["dropped_duplicates"] == 1 and stats["dropped_invalid_or_empty"] == 2


def test_prepare_chunk_requires_text_column():
    import pytest
    with pytest.raises(ValueError):
        prepare_chunk(pd.DataFrame({"body": ["x"]}))


def test_pipeline_populates_all_tables_and_every_doc_has_an_emotion(pipeline_result):
    eng = get_engine(pipeline_result["db_url"])
    with eng.connect() as c:
        n_docs = c.execute(text("SELECT COUNT(*) FROM documents")).scalar()
        no_emotion = c.execute(text(
            "SELECT COUNT(*) FROM documents d WHERE NOT EXISTS "
            "(SELECT 1 FROM document_emotions e WHERE e.doc_id = d.doc_id)")).scalar()
        n_topics = c.execute(text("SELECT COUNT(*) FROM topics")).scalar()
        n_doc_topics = c.execute(text("SELECT COUNT(*) FROM document_topics")).scalar()
    assert n_docs == pipeline_result["new_documents"] > 2000
    assert pipeline_result["kept"] >= pipeline_result["new_documents"]  # cross-chunk duplicates are skipped by the DB
    assert no_emotion == 0
    assert n_topics == 6
    assert n_doc_topics == n_docs


def test_ingest_is_idempotent(pipeline_result, model_dir):
    eng = get_engine(pipeline_result["db_url"])
    with eng.connect() as c:
        before = c.execute(text("SELECT COUNT(*) FROM documents")).scalar()
    run_pipeline(n_synthetic=2500, model_dir=model_dir, db_url=pipeline_result["db_url"], n_topics=6, chunk_size=900)
    with eng.connect() as c:
        after = c.execute(text("SELECT COUNT(*) FROM documents")).scalar()
    assert before == after


def test_every_named_query_runs(pipeline_result):
    eng, rid = get_engine(pipeline_result["db_url"]), pipeline_result["run_id"]
    params = {
        "daily_emotion_volume": {"run_id": rid},
        "emotion_trend_7d": {"run_id": rid, "emotion": "anger"},
        "emotion_spikes": {"run_id": rid, "z_min": 3.0, "limit": 10},
        "emotion_by_source": {"run_id": rid},
        "top_topics_by_emotion": {"run_id": rid, "top_n": 2},
        "negative_driver_topics": {"run_id": rid, "neg": list(NEGATIVE_EMOTIONS), "min_docs": 10},
        "emotion_cooccurrence": {"run_id": rid, "limit": 5},
    }
    assert set(params) == set(load_queries())
    for name, p in params.items():
        df = run_query(eng, name, **p)
        assert isinstance(df, pd.DataFrame), name
        assert len(df) > 0, name


def test_spike_query_finds_planted_anger_spike(pipeline_result):
    eng = get_engine(pipeline_result["db_url"])
    df = run_query(eng, "emotion_spikes", run_id=pipeline_result["run_id"], z_min=3.0, limit=3)
    top = df.iloc[0]
    assert top["emotion"] == "anger"
    assert top["day"] in {"2026-11-10", "2026-11-11", "2026-11-12"}  # planted on days 40-42


def test_negative_rates_are_valid_probabilities(pipeline_result):
    eng = get_engine(pipeline_result["db_url"])
    df = run_query(eng, "negative_driver_topics", run_id=pipeline_result["run_id"],
                   neg=list(NEGATIVE_EMOTIONS), min_docs=10)
    assert df["negative_rate"].between(0, 1).all()
    assert (df["n_negative"] <= df["n_docs"]).all()


def test_moving_average_and_wow_columns(pipeline_result):
    eng = get_engine(pipeline_result["db_url"])
    df = run_query(eng, "emotion_trend_7d", run_id=pipeline_result["run_id"], emotion="anger")
    assert {"ma_7d", "wow_change"} <= set(df.columns)
    assert df["wow_change"].iloc[:7].isna().all()   # LAG(7) has no value for the first week
