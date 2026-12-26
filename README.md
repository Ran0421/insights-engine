# Insights Engine

An end-to-end social-listening system: it ingests text from reviews, forums and social posts, detects
**multiple emotions per document**, discovers **topics**, stores everything in a **relational SQL schema**,
finds **emotion spikes** with window-function queries, and serves it all through a **FastAPI** service
that ships as a Docker image.

Built as a portfolio project for a data-scientist role working on consumer-insight NLP. The sections
below say exactly what has and has not been run.

```
CSV / stream ─► clean + dedupe ─► emotion model ─► topic model ─► SQL store ─► analytics queries ─► FastAPI
 (chunked)       (sha1 doc ids)   (multi-label)     (LDA)        (SQLite/PG)   (windows, CTEs)       /predict /insights/*
```

## Quick start (CPU only, about 1 minute)

```bash
pip install -r requirements.txt pytest httpx
make train-baseline      # TF-IDF + logistic regression on synthetic data (seconds)
make pipeline            # ingest -> predict -> topics -> SQL -> prints spike / topic / co-occurrence report
make test                # 22 tests
make serve               # http://localhost:8000/docs
```

```bash
curl -s localhost:8000/predict -H 'content-type: application/json' \
  -d '{"texts":["The delivery was late and I am furious","Love the battery life!"]}'
curl -s 'localhost:8000/insights/spikes?z_min=3'
```

## The real model (transfer learning on GoEmotions)

```bash
pip install -r requirements-dl.txt                 # torch, transformers, datasets
make train-baseline-goemotions                     # classical baseline on the real data: your comparison number
make train-transformer                             # fine-tune DistilBERT (use a GPU: Colab T4 / SageMaker)
python -m insights.bench --model-dir artifacts/emotion_model [--quantize]   # latency + throughput
```

[GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) has 28 emotion labels
and is genuinely multi-label. Fill this table in with **your own numbers** after running both:

| Model | micro-F1 | macro-F1 | p50 latency (batch 32, CPU) | notes |
|---|---|---|---|---|
| TF-IDF + OvR logistic regression | 0.533 | 0.454 | 1.74 ms | GoEmotions test set; thresholds tuned on validation; latency measured on synthetic-length text |
| DistilBERT fine-tuned (BCE + pos_weight) | in progress | in progress | in progress | `make train-transformer` |
| DistilBERT + int8 dynamic quantisation | in progress | in progress | in progress | `TransformerEmotionModel.load(dir, quantize=True)` |

## How it maps to the job description

| JD requirement | Where it lives |
|---|---|
| Transfer learning, training ML models | `transformer.py`: fine-tunes a pretrained encoder with a multi-label head |
| Emotion detection, multi-label solutions | per-label sigmoid + BCE, `pos_weight` for rare labels, per-label threshold tuning (`metrics.py`) |
| NLP topic modeling | `topics.py`: LDA, bounded-sample fit, batch assignment, diversity and perplexity sweep |
| Data cleaning, missing fields, outliers, trends | `data.clean_text`, `pipeline.prepare_chunk`, SQL spike detection |
| Python data-science stack | pandas, NumPy, scikit-learn throughout |
| Production deep networks | length-sorted batching, int8 quantisation, FastAPI with input validation, Docker, health and metrics endpoints |
| Large-volume data processing | chunked CSV reading, bounded memory, keyset pagination, idempotent inserts |
| SQL / relational schema design | `sql/schema.sql` (6 tables, FKs, composite keys, indexes); `sql/analytics.sql` |
| SageMaker / AWS | `deploy/` (templates: see status below) |
| Agile | tests + Makefile + small modules; describe your own sprint process honestly |

## SQL highlights (`sql/analytics.sql`)

- `emotion_trend_7d`: `AVG() OVER (ROWS BETWEEN 6 PRECEDING ...)` moving average and `LAG(n, 7)` week-over-week change
- `emotion_spikes`: z-score against a trailing 14-day baseline using window frames (std-dev from `AVG(x)` and `AVG(x*x)`)
- `top_topics_by_emotion`: `ROW_NUMBER() OVER (PARTITION BY ...)` top-N per group
- `negative_driver_topics`: CTE + `LEFT JOIN` conditional rate with `HAVING`
- `emotion_cooccurrence`: self-join with `a.emotion < b.emotion` to avoid mirrored pairs
- Ingest is idempotent: `doc_id = sha1(source | timestamp | cleaned text)` with `ON CONFLICT DO NOTHING`

## Design decisions worth being able to explain

1. **Multi-label, not multi-class.** Independent sigmoids with BCE; a softmax would force exactly one emotion.
2. **Per-label thresholds tuned on validation, scored on test.** Rare emotions need lower thresholds than 0.5; tuning and scoring on the same split would inflate results. If nothing crosses its threshold, the arg-max label is used so no document is left unlabeled.
3. **Class imbalance.** `pos_weight` (clipped at 20) in the loss; the baseline uses `class_weight="balanced"`.
4. **A baseline first.** TF-IDF + logistic regression is the number the transformer must beat to justify its cost.
5. **Topic count.** Held-out perplexity keeps improving as k grows, so `sweep_n_topics` reports it next to topic diversity; you still read the top words.
6. **Serving.** Inference endpoint is a plain `def` so FastAPI runs it in a thread pool and the event loop is not blocked; requests are capped at 64 texts.
7. **Data model.** Emotions are stored long-format (one row per document, emotion, run) so multi-label data is directly queryable; every output is tagged with a `run_id` for reproducibility.

## What has been tested, and what has not

| Component | Status |
|---|---|
| Cleaning, metrics, threshold tuning, data generator | unit-tested |
| sklearn baseline, pipeline, SQL schema and all 7 queries, API (incl. validation and 404s) | tested end to end on SQLite with synthetic data (22 tests) |
| Transformer fine-tuning and inference (`transformer.py`) | **compiles, never executed.** torch/transformers were not installed where this was written. Expect to fix small API-version issues on your first run |
| Dockerfile | **not built** |
| `deploy/` SageMaker + ECS instructions | **templates, not run** |
| PostgreSQL | **not tested**; see `deploy/AWS.md` section 4 for expected changes |

Known limitations:

- Synthetic-data metrics only prove the plumbing works. Do not quote them as model quality. The synthetic labels come from templates, so scores are artificially high.
- The spike query's trailing baseline gets contaminated by multi-day spikes: in the demo the first day scores z≈10.9 and the second day is much lower because the first day already lifted the baseline. A median/MAD baseline would be more robust.
- LDA on short texts is noisy; BERTopic (embeddings + clustering) is the natural upgrade.
- Window frames assume roughly one row per day; days with no documents are not filled in.

## Layout

```
src/insights/   base.py baseline.py transformer.py topics.py metrics.py data.py
                db.py queries.py pipeline.py api.py train.py registry.py bench.py
sql/            schema.sql analytics.sql
tests/          22 tests (pytest)
deploy/         AWS.md sagemaker_launch.py sagemaker_entry.py
Dockerfile  Makefile  requirements.txt  requirements-dl.txt
```
