"""Common interface for every emotion model backend (sklearn baseline, transformer)."""
import json
from pathlib import Path

import numpy as np


class EmotionModel:
    """Multi-label emotion classifier. Subclasses implement predict_proba().

    thresholds are per-label decision thresholds tuned on a validation set; a label is
    assigned when its probability >= its threshold. If nothing crosses a threshold the
    arg-max label is used so every document gets at least one label.
    """

    backend = "base"
    labels: list
    thresholds: np.ndarray

    def predict_proba(self, texts) -> np.ndarray:  # shape (n_docs, n_labels)
        raise NotImplementedError

    def predict(self, texts) -> list:
        probs = self.predict_proba(texts)
        out = []
        for row in probs:
            hits = [
                (self.labels[j], float(row[j]))
                for j in range(len(self.labels))
                if row[j] >= self.thresholds[j]
            ]
            if not hits:
                j = int(row.argmax())
                hits = [(self.labels[j], float(row[j]))]
            hits.sort(key=lambda kv: -kv[1])
            out.append(
                {
                    "emotions": [{"label": l, "score": round(s, 4)} for l, s in hits],
                    "scores": {l: round(float(p), 4) for l, p in zip(self.labels, row)},
                }
            )
        return out


def save_meta(out_dir, backend, labels, thresholds, extra=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "backend": backend,
        "labels": list(labels),
        "thresholds": [float(t) for t in thresholds],
        **(extra or {}),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))


def read_meta(model_dir) -> dict:
    return json.loads((Path(model_dir) / "meta.json").read_text())
