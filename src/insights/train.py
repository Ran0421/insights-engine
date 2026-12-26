"""Train an emotion model, tune per-label thresholds on validation, report test metrics.

    python -m insights.train --backend sklearn     --dataset synthetic  --out artifacts/emotion_model
    python -m insights.train --backend transformer --dataset goemotions --out artifacts/emotion_model
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from .base import save_meta
from .data import SYNTHETIC_EMOTIONS, clean_text, load_goemotions, split_df, synthetic_corpus
from .metrics import multilabel_report, tune_thresholds


def run_training(backend="sklearn", dataset="synthetic", out_dir="artifacts/emotion_model",
                 n_synthetic=6000, epochs=3, base_model=None, batch_size=32) -> dict:
    if dataset == "synthetic":
        labels = SYNTHETIC_EMOTIONS
        train, val, test = split_df(synthetic_corpus(n_synthetic))
    elif dataset == "goemotions":
        labels, train, val, test = load_goemotions()
    else:
        raise ValueError(dataset)

    for df in (train, val, test):
        df["text"] = df["text"].map(clean_text)
    Ytr, Yva, Yte = (d[labels].values.astype(int) for d in (train, val, test))
    out = Path(out_dir)
    t0 = time.time()

    if backend == "sklearn":
        from .baseline import SklearnEmotionModel
        model = SklearnEmotionModel(labels).fit(train["text"], Ytr)
    elif backend == "transformer":
        from .config import BASE_MODEL
        from .transformer import TransformerEmotionModel, train_transformer
        train_transformer(train["text"], Ytr, val["text"], Yva, labels, out,
                          base_model=base_model or BASE_MODEL, epochs=epochs, batch_size=batch_size)
        model = TransformerEmotionModel.load(out)
    else:
        raise ValueError(backend)
    train_seconds = time.time() - t0

    # Thresholds are tuned on validation and evaluated on test (never tune and score on one split).
    model.thresholds = tune_thresholds(Yva, model.predict_proba(val["text"]))
    P_test = model.predict_proba(test["text"])
    metrics = {
        "backend": backend, "dataset": dataset, "n_train": len(train), "n_val": len(val),
        "n_test": len(test), "train_seconds": round(train_seconds, 1),
        "test_default_threshold_0.5": multilabel_report(Yte, P_test, 0.5, labels),
        "test_tuned_thresholds": multilabel_report(Yte, P_test, model.thresholds, labels),
    }

    if backend == "sklearn":
        model.save(out)
    else:
        model.save_thresholds(out)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["sklearn", "transformer"], default="sklearn")
    ap.add_argument("--dataset", choices=["synthetic", "goemotions"], default="synthetic")
    ap.add_argument("--out", default="artifacts/emotion_model")
    ap.add_argument("--n-synthetic", type=int, default=6000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--base-model", default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    a = ap.parse_args()
    m = run_training(a.backend, a.dataset, a.out, a.n_synthetic, a.epochs, a.base_model, a.batch_size)
    for key in ("test_default_threshold_0.5", "test_tuned_thresholds"):
        r = m[key]
        print(f"{key:28s} micro-F1={r['f1_micro']:.3f} macro-F1={r['f1_macro']:.3f} "
              f"hamming={r['hamming_loss']:.3f} auc={r['roc_auc_macro']:.3f}")
    print(f"saved to {a.out} (train {m['train_seconds']}s)")


if __name__ == "__main__":
    main()
