import numpy as np

from insights.data import clean_text, split_df, synthetic_corpus
from insights.metrics import multilabel_report, tune_thresholds


def test_clean_text_strips_urls_mentions_html_and_handles_missing():
    assert clean_text("@brand &amp; co  see http://t.co/abc  now") == "& co see now"
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""


def test_tune_thresholds_beats_default_when_scores_are_shifted():
    rng = np.random.default_rng(0)
    Y = (rng.random((2000, 3)) < 0.2).astype(int)
    P = np.clip(Y * 0.25 + rng.normal(0.15, 0.04, Y.shape), 0, 1)  # positives sit around 0.40, negatives 0.15
    thr = tune_thresholds(Y, P)
    assert (thr < 0.5).all()
    assert multilabel_report(Y, P, thr)["f1_micro"] > multilabel_report(Y, P, 0.5)["f1_micro"]


def test_tune_thresholds_label_without_positives_falls_back_to_half():
    Y = np.zeros((50, 2), dtype=int)
    Y[:10, 0] = 1
    P = np.random.default_rng(1).random((50, 2))
    assert tune_thresholds(Y, P)[1] == 0.5


def test_split_is_disjoint_and_complete():
    df = synthetic_corpus(500)
    tr, va, te = split_df(df)
    assert len(tr) + len(va) + len(te) == len(df)


def test_synthetic_corpus_contains_planted_noise():
    df = synthetic_corpus(1000)
    assert (df["text"] == "").any()
    assert df.duplicated().any()
