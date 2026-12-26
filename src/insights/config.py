"""Central configuration. Everything is overridable with environment variables so the
same code runs locally, in Docker and on AWS without edits."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SQL_DIR = ROOT / "sql"
DATA_DIR = ROOT / "data"

MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT / "artifacts" / "emotion_model"))
DB_URL = os.getenv("DB_URL", f"sqlite:///{DATA_DIR / 'insights.db'}")
BASE_MODEL = os.getenv("BASE_MODEL", "distilbert-base-uncased")
MAX_LEN = int(os.getenv("MAX_LEN", "128"))

# Union of the synthetic label set and GoEmotions' negative-valence labels.
NEGATIVE_EMOTIONS = (
    "anger", "annoyance", "disapproval", "disgust", "fear", "nervousness",
    "sadness", "grief", "disappointment", "embarrassment", "remorse",
)
