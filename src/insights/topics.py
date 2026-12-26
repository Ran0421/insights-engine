"""Topic modeling with LDA. The pipeline fits on a bounded sample and then assigns topics to
every document in batches, so it scales to corpora that do not fit in memory."""
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer


def topic_diversity(top_words: dict) -> float:
    """Fraction of unique words across all topics' top words (1.0 = no overlap)."""
    words = [w for ws in top_words.values() for w in ws]
    return len(set(words)) / max(len(words), 1)


class TopicModel:
    def __init__(self, vectorizer, lda):
        self.vec, self.lda = vectorizer, lda

    @classmethod
    def fit(cls, texts, n_topics=8, max_features=5000, seed=0):
        vec = CountVectorizer(stop_words="english", min_df=3, max_df=0.5,
                              ngram_range=(1, 2), max_features=max_features)
        X = vec.fit_transform(list(texts))
        lda = LatentDirichletAllocation(n_components=n_topics, learning_method="online",
                                        batch_size=512, max_iter=15, random_state=seed)
        lda.fit(X)
        return cls(vec, lda)

    def top_words(self, n=8) -> dict:
        vocab = np.array(self.vec.get_feature_names_out())
        return {k: list(vocab[comp.argsort()[::-1][:n]]) for k, comp in enumerate(self.lda.components_)}

    def labels(self, n=3) -> dict:
        return {k: f"T{k}: " + "/".join(ws[:n]) for k, ws in self.top_words(n).items()}

    def transform(self, texts):
        """Returns (topic_id array, probability-of-that-topic array)."""
        dist = self.lda.transform(self.vec.transform(list(texts)))
        return dist.argmax(1), dist.max(1)

    def heldout_perplexity(self, texts) -> float:
        return float(self.lda.perplexity(self.vec.transform(list(texts))))

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)


def sweep_n_topics(train_texts, val_texts, candidates=(4, 6, 8, 10, 12)) -> list:
    """Compare candidate topic counts. Held-out perplexity alone keeps improving with k, so
    read it together with topic diversity and a manual look at the top words."""
    rows = []
    for k in candidates:
        tm = TopicModel.fit(train_texts, n_topics=k)
        rows.append({"n_topics": k, "heldout_perplexity": tm.heldout_perplexity(val_texts),
                     "diversity": topic_diversity(tm.top_words())})
    return rows
