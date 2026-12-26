"""Multi-label evaluation and per-label threshold tuning."""
import numpy as np
from sklearn.metrics import (
    f1_score, hamming_loss, precision_recall_fscore_support, roc_auc_score,
)


def multilabel_report(Y, P, thresholds=0.5, labels=None) -> dict:
    Y = np.asarray(Y).astype(int)
    P = np.asarray(P, dtype=float)
    thr = np.broadcast_to(np.asarray(thresholds, dtype=float), (Y.shape[1],))
    pred = (P >= thr).astype(int)

    prec, rec, f1, sup = precision_recall_fscore_support(Y, pred, average=None, zero_division=0)
    micro = precision_recall_fscore_support(Y, pred, average="micro", zero_division=0)
    has = sup > 0
    aucs = []
    for j in range(Y.shape[1]):
        if 0 < Y[:, j].sum() < len(Y):
            aucs.append(roc_auc_score(Y[:, j], P[:, j]))

    names = labels or [str(j) for j in range(Y.shape[1])]
    return {
        "f1_micro": float(micro[2]),
        "precision_micro": float(micro[0]),
        "recall_micro": float(micro[1]),
        "f1_macro": float(f1[has].mean()) if has.any() else 0.0,
        "f1_samples": float(f1_score(Y, pred, average="samples", zero_division=0)),
        "hamming_loss": float(hamming_loss(Y, pred)),
        "roc_auc_macro": float(np.mean(aucs)) if aucs else None,
        "per_label": {
            names[j]: {
                "precision": float(prec[j]), "recall": float(rec[j]),
                "f1": float(f1[j]), "support": int(sup[j]),
            }
            for j in range(Y.shape[1])
        },
    }


def tune_thresholds(Y, P, grid=None) -> np.ndarray:
    """Pick, per label, the threshold that maximises F1 on a validation set.
    Labels with no positives fall back to 0.5. Always evaluate on a *different* split."""
    Y = np.asarray(Y).astype(int)
    grid = np.linspace(0.05, 0.95, 19) if grid is None else grid
    best = np.full(Y.shape[1], 0.5)
    for j in range(Y.shape[1]):
        if Y[:, j].sum() == 0:
            continue
        scores = [f1_score(Y[:, j], (P[:, j] >= t).astype(int), zero_division=0) for t in grid]
        best[j] = grid[int(np.argmax(scores))]
    return best
