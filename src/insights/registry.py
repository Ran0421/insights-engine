"""Load whichever backend a saved model directory was trained with."""
from pathlib import Path

from .base import read_meta
from .config import MODEL_DIR


def load_model(model_dir=None, **kwargs):
    model_dir = Path(model_dir or MODEL_DIR)
    backend = read_meta(model_dir)["backend"]
    if backend == "sklearn":
        from .baseline import SklearnEmotionModel
        return SklearnEmotionModel.load(model_dir)
    if backend == "transformer":
        from .transformer import TransformerEmotionModel
        return TransformerEmotionModel.load(model_dir, **kwargs)
    raise ValueError(f"Unknown backend {backend!r} in {model_dir}/meta.json")
