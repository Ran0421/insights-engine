"""Classical baseline: TF-IDF + one-vs-rest logistic regression. Fast, CPU-only, and the
number the transformer has to beat to justify its cost."""
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

from .base import EmotionModel, read_meta, save_meta


class SklearnEmotionModel(EmotionModel):
    backend = "sklearn"

    def __init__(self, labels, thresholds=None, pipeline=None, C=4.0):
        self.labels = list(labels)
        self.thresholds = np.full(len(self.labels), 0.5) if thresholds is None else np.asarray(thresholds)
        self.pipeline = pipeline
        self.C = C

    def fit(self, texts, Y):
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200_000)),
            ("clf", OneVsRestClassifier(
                LogisticRegression(C=self.C, max_iter=1000, class_weight="balanced"), n_jobs=-1)),
        ])
        self.pipeline.fit(list(texts), np.asarray(Y).astype(int))
        return self

    def predict_proba(self, texts) -> np.ndarray:
        return self.pipeline.predict_proba(list(texts))

    def save(self, out_dir):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, out / "model.joblib")
        save_meta(out, self.backend, self.labels, self.thresholds)

    @classmethod
    def load(cls, model_dir):
        meta = read_meta(model_dir)
        return cls(meta["labels"], meta["thresholds"], joblib.load(Path(model_dir) / "model.joblib"))
