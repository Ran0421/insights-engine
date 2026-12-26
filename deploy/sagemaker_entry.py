"""Entry point executed inside the SageMaker training container. TEMPLATE: not run.
SageMaker passes hyperparameters as CLI args and expects the model in SM_MODEL_DIR."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, "/opt/ml/code/src")

from insights.train import run_training  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--dataset", default="goemotions")
ap.add_argument("--batch-size", type=int, default=32)
a, _ = ap.parse_known_args()

metrics = run_training(
    backend="transformer", dataset=a.dataset,
    out_dir=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"),
    epochs=a.epochs, batch_size=a.batch_size,
)
print("test micro-F1 (tuned thresholds):", metrics["test_tuned_thresholds"]["f1_micro"])
