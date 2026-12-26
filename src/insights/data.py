"""Data loading, text cleaning and a synthetic social-media corpus for offline runs/tests."""
import html
import re

import numpy as np
import pandas as pd

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
WS_RE = re.compile(r"\s+")


def clean_text(s) -> str:
    """Light cleaning for web text: unescape HTML, drop URLs and @mentions, squeeze spaces.
    Case and punctuation are kept on purpose - transformer tokenizers use them."""
    if s is None or (not isinstance(s, str) and pd.isna(s)):
        return ""
    s = html.unescape(str(s))
    s = URL_RE.sub(" ", s)
    s = MENTION_RE.sub(" ", s)
    return WS_RE.sub(" ", s).strip()


# --------------------------------------------------------------------------- GoEmotions
def load_goemotions():
    """Returns (label_names, train_df, val_df, test_df); each df has `text` + one 0/1 column
    per label. Needs `pip install datasets` and internet access."""
    from datasets import load_dataset

    ds = load_dataset("google-research-datasets/go_emotions", "simplified")
    names = ds["train"].features["labels"].feature.names

    def to_df(split):
        d = ds[split].to_pandas()
        Y = np.zeros((len(d), len(names)), dtype=np.float32)
        for i, labs in enumerate(d["labels"]):
            Y[i, list(labs)] = 1
        out = pd.DataFrame(Y, columns=names)
        out.insert(0, "text", d["text"].values)
        return out

    return list(names), to_df("train"), to_df("validation"), to_df("test")


# --------------------------------------------------------------------------- synthetic
SYNTHETIC_EMOTIONS = [
    "joy", "anger", "sadness", "fear", "surprise",
    "disgust", "admiration", "disappointment", "neutral",
]
ASPECTS = ["battery life", "delivery", "customer support", "price", "packaging", "app experience"]
SOURCES = ["twitter", "reddit", "amazon_reviews", "forum"]
PHRASES = {
    "joy": ["made my day", "is absolutely wonderful", "I love it so much", "is pure happiness", "makes me smile"],
    "anger": ["is infuriating", "makes me furious", "is completely unacceptable", "I am so angry about it", "is outrageous"],
    "sadness": ["left me heartbroken", "is so sad and depressing", "makes me want to cry", "I feel miserable about it", "is gloomy"],
    "fear": ["worries me a lot", "is scary and I am anxious", "I am afraid it will fail", "makes me nervous", "is frightening"],
    "surprise": ["was totally unexpected", "shocked me", "I did not see that coming", "is astonishing", "came out of nowhere"],
    "disgust": ["is revolting", "is gross and disgusting", "left a horrible taste", "is repulsive", "makes me sick"],
    "admiration": ["is impressively well made", "the team deserves respect", "I truly admire the craftsmanship", "is brilliant work", "is remarkable"],
    "disappointment": ["fell short of expectations", "was a letdown", "I expected so much more", "is underwhelming", "was not worth it"],
    "neutral": ["arrived on tuesday", "is in the box", "was listed as standard", "has a grey finish", "comes with a manual"],
}
OPENERS = ["Honestly,", "Update:", "Day 3 review.", "Just saying,", "FYI:", "", "", "Quick note -"]
CLOSERS = ["Thanks.", "", "", "Posting this for others.", "That is all.", "More later."]


def synthetic_corpus(n=3000, seed=7, days=60, start="2026-10-01") -> pd.DataFrame:
    """Template-generated multi-label corpus with: noisy labels, URLs/@mentions, exact
    duplicates, empty rows, and a planted 3-day spike of anger about `delivery`
    (days 40-42) so the SQL anomaly query has something real to find.

    Metrics on this data are NOT meaningful evidence of model quality; it exists so the
    whole pipeline can run offline and be tested end to end."""
    rng = np.random.default_rng(seed)
    start_ts = pd.Timestamp(start)
    E = SYNTHETIC_EMOTIONS
    Y = np.zeros((n, len(E)), dtype=np.float32)
    rows = []
    for i in range(n):
        day = int(rng.integers(0, days))
        aspect = ASPECTS[int(rng.integers(len(ASPECTS)))]
        k = 2 if rng.random() < 0.3 else 1
        emos = [str(e) for e in rng.choice(E, size=k, replace=False)]
        if 40 <= day <= 42 and rng.random() < 0.5:  # planted spike
            aspect = "delivery"
            rest = [e for e in emos if e != "anger"][:1] if k == 2 else []
            emos = ["anger"] + rest
        for e in emos:
            Y[i, E.index(e)] = 1
        parts = []
        for e in emos:
            shown = e
            if rng.random() < 0.08:  # label noise: text expresses a different emotion
                shown = str(rng.choice([x for x in E if x != e]))
            parts.append(f"Regarding the {aspect}: {PHRASES[shown][int(rng.integers(5))]}.")
        text = " ".join([OPENERS[int(rng.integers(len(OPENERS)))]] + parts + [CLOSERS[int(rng.integers(len(CLOSERS)))]])
        if rng.random() < 0.15:
            text += " http://t.co/x" + str(int(rng.integers(1000, 9999)))
        if rng.random() < 0.15:
            text = "@brandcare " + text
        ts = start_ts + pd.Timedelta(days=day, seconds=int(rng.integers(0, 86400)))
        rows.append((text.strip(), SOURCES[int(rng.integers(len(SOURCES)))], ts))
    df = pd.DataFrame(rows, columns=["text", "source", "created_at"])
    df = pd.concat([df, pd.DataFrame(Y, columns=E)], axis=1)
    dups = df.sample(frac=0.02, random_state=seed)               # exact duplicates (re-scraped posts)
    df = pd.concat([df, dups], ignore_index=True)
    blank = df.sample(frac=0.01, random_state=seed + 1).index    # empty rows
    df.loc[blank, "text"] = ""
    return df.sample(frac=1.0, random_state=seed + 2).reset_index(drop=True)


def split_df(df, val=0.15, test=0.15, seed=0):
    idx = np.random.default_rng(seed).permutation(len(df))
    n_test, n_val = int(len(df) * test), int(len(df) * val)
    pick = lambda ix: df.iloc[ix].reset_index(drop=True)
    return pick(idx[n_test + n_val:]), pick(idx[n_test:n_test + n_val]), pick(idx[:n_test])
