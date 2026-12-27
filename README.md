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
(including neutral) and is genuinely multi-label. Results below are **one run each** on the official test
split (5,427 posts). Per-label thresholds were tuned on the validation split, never on test.

| Model | micro-F1 | macro-F1 | AUC (macro) | p50 latency, batch of 32 | hardware and notes |
|---|---|---|---|---|---|
| TF-IDF + OvR logistic regression | 0.533 | 0.454 | 0.884 | 1.74 ms | Apple-silicon MacBook Air CPU; 4 s to train |
| DistilBERT fine-tuned (BCE + pos_weight, 3 epochs) | **0.581** | **0.508** | **0.934** | 34.2 ms (GPU), 966.6 ms (CPU) | Colab T4 GPU, about 3.5 min to train; the CPU figure is Colab's CPU |
| DistilBERT + int8 dynamic quantisation | 0.577 | 0.490 | not measured | 811.3 ms (CPU) | Colab CPU; 1.19x faster than fp32 on the same CPU, at -0.004 micro-F1 and -0.018 macro-F1 |

What the results show:

- **Tuned vs tuned, the transformer wins:** +0.048 micro-F1, +0.054 macro-F1, +0.050 AUC over the baseline.
- **At the default 0.5 threshold it does not:** micro-F1 0.489 vs the baseline's 0.522, and Hamming loss 0.068. The `pos_weight` loss makes it over-predict, and per-label threshold tuning recovered +0.092 micro-F1 (Hamming loss 0.040).
- **Strongest labels:** gratitude 0.91, amusement 0.83, love 0.81 (F1). **Weakest:** relief 0.22 (11 test examples), realization 0.25, grief 0.29 (6 examples), disappointment 0.31. Rare labels have so few test examples that their F1 is unstable, and they pull macro-F1 down.
- **The transformer needs a GPU to be practical:** 942 docs/s on a T4 vs 31.5 docs/s on Colab's CPU.
- **Latencies are not comparable across rows with different hardware.** The baseline figure is a Mac CPU; the transformer figures are Colab. All were measured on short templated text from the synthetic generator, not on real GoEmotions comments.

## How it maps to the job description

| JD requirement | Where it lives |
|---|---|
| Transfer learning, training ML models | `transformer.py`: fine-tunes a pretrained encoder with a multi-label head |
| Emotion detection, multi-label solutions | per-label sigmoid + BCE, `pos_weight` for rare labels, per-label threshold tuning (`metrics.py`) |
| NLP topic modeling | `topics.py`: LDA, bounded-sample fit, batch assignment, diversity and perplexity sweep |
| Data cleaning, missing fields, outliers, trends | `data.clean_text`, `pipeline.prepare_chunk`, SQL spike detection |
| Python data-science stack | pandas, NumPy, scikit-learn throughout |
| Production deep networks | length-sorted batching, int8 quantisation (measured: 1.19x faster on CPU for -0.004 micro-F1), FastAPI with input validation, Docker, health and metrics endpoints |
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
3. **Class imbalance.** `pos_weight` (clipped at 20) in the loss; the baseline uses `class_weight="balanced"`. The cost is over-prediction at the default 0.5 threshold (Hamming loss 0.068 vs 0.040 after tuning), which is why decision 2 matters.
4. **A baseline first.** TF-IDF + logistic regression is the number the transformer must beat to justify its cost.
5. **Topic count.** Held-out perplexity keeps improving as k grows, so `sweep_n_topics` reports it next to topic diversity; you still read the top words.
6. **Serving.** Inference endpoint is a plain `def` so FastAPI runs it in a thread pool and the event loop is not blocked; requests are capped at 64 texts.
7. **Data model.** Emotions are stored long-format (one row per document, emotion, run) so multi-label data is directly queryable; every output is tagged with a `run_id` for reproducibility.

## What has been tested, and what has not

| Component | Status |
|---|---|
| Cleaning, metrics, threshold tuning, data generator | unit-tested |
| sklearn baseline, pipeline, SQL schema and all 7 queries, API (incl. validation and 404s) | tested end to end on SQLite with synthetic data (22 tests) |
| Transformer fine-tuning and inference (`transformer.py`) | **run for real:** DistilBERT fine-tuned and evaluated on GoEmotions on a Colab T4 (results above, transformers 5.27.1). Also tested offline on a tiny random model: train, reload, threshold tuning, predict, benchmark, int8 quantisation and the SQL pipeline |
| FastAPI service with the transformer model | **not run.** The API tests use the sklearn backend; the batch pipeline was run with a transformer backend only in the offline tiny-model test |
| Dockerfile | **not built** |
| `deploy/` SageMaker + ECS instructions | **templates, not run** |
| PostgreSQL | **not tested**; see `deploy/AWS.md` section 4 for expected changes |

Known limitations:

- Metrics from the synthetic demo (`make train-baseline`) only prove the plumbing works. Do not quote them as model quality. The synthetic labels come from templates, so scores are artificially high. The GoEmotions table above is the real evaluation.
- The GoEmotions numbers are a single run with one seed and no confidence intervals.
- Validation micro-F1 (at threshold 0.5) was still rising at epoch 3 (0.436, 0.461, 0.496); more epochs were not tried.
- PyTorch warns that the eager-mode quantisation functions used for int8 are deprecated and will be removed in a future release, so that path will need migrating.
- Int8 AUC was not measured, and latencies were measured on short templated text rather than real comments.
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
