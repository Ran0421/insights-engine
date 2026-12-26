"""Latency / throughput benchmark that works with any EmotionModel backend."""
import time

import numpy as np


def benchmark(model, texts, batch_size=32, n_batches=20, warmup=2) -> dict:
    texts = list(texts)

    def batch(i):
        return [texts[(i * batch_size + j) % len(texts)] for j in range(batch_size)]

    for i in range(warmup):
        model.predict_proba(batch(i))
    lat = []
    for i in range(n_batches):
        t = time.perf_counter()
        model.predict_proba(batch(i))
        lat.append((time.perf_counter() - t) * 1000)
    lat = np.array(lat)
    return {
        "backend": model.backend,
        "batch_size": batch_size,
        "p50_ms": round(float(np.percentile(lat, 50)), 2),
        "p95_ms": round(float(np.percentile(lat, 95)), 2),
        "docs_per_sec": round(batch_size / (lat.mean() / 1000), 1),
    }


def main():
    import argparse
    import json

    from .config import MODEL_DIR
    from .data import synthetic_corpus
    from .registry import load_model

    ap = argparse.ArgumentParser(description="Benchmark a saved emotion model on sample texts.")
    ap.add_argument("--model-dir", default=str(MODEL_DIR))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--quantize", action="store_true", help="transformer only: int8 dynamic quantisation (CPU)")
    a = ap.parse_args()
    kw = {"quantize": True} if a.quantize else {}
    model = load_model(a.model_dir, **kw)
    texts = [t for t in synthetic_corpus(500)["text"] if t]
    print(json.dumps(benchmark(model, texts, batch_size=a.batch_size), indent=2))


if __name__ == "__main__":
    main()
