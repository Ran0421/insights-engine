"""Launch a SageMaker Hugging Face training job. TEMPLATE: not run. Check the AWS docs for a
currently supported (transformers, pytorch, python) version combination before using.

    python deploy/sagemaker_launch.py --role arn:aws:iam::<acct>:role/<role> --bucket <bucket>
"""
import argparse

import sagemaker
from sagemaker.huggingface import HuggingFace

ap = argparse.ArgumentParser()
ap.add_argument("--role", required=True)
ap.add_argument("--bucket", required=True)
ap.add_argument("--instance", default="ml.g4dn.xlarge")
ap.add_argument("--epochs", type=int, default=3)
a = ap.parse_args()

estimator = HuggingFace(
    entry_point="sagemaker_entry.py",
    source_dir="deploy",                     # uploaded together with ../src via `dependencies`
    dependencies=["src"],
    role=a.role,
    instance_type=a.instance,
    instance_count=1,
    use_spot_instances=True,                 # cheaper; needs max_wait >= max_run
    max_run=3 * 3600,
    max_wait=4 * 3600,
    transformers_version="4.49",             # <- verify against supported SageMaker containers
    pytorch_version="2.5",                   # <- verify
    py_version="py311",                      # <- verify
    hyperparameters={"epochs": a.epochs, "dataset": "goemotions"},
    output_path=f"s3://{a.bucket}/insights/models",
    sagemaker_session=sagemaker.Session(default_bucket=a.bucket),
)
estimator.fit(wait=True)
print("model artifact:", estimator.model_data)
