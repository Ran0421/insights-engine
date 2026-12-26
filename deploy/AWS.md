# Deploying on AWS

> **Status: none of this has been run.** The application code is tested locally (22 tests). The
> Dockerfile, the SageMaker launcher and the commands below are templates written against the AWS
> docs. Expect to adjust names, regions, IAM and library versions. Do a real deployment once, fix
> what breaks, and *then* describe it as done on your resume.

## Target architecture

```
 raw CSV/JSON ──► S3 (raw/) ──► SageMaker Training job (HF estimator, spot) ──► S3 (models/model.tar.gz)
                                                                                    │
 ECR image ◄── docker build ◄── GitHub                                              ▼
     │                                                                  ECS Fargate service (FastAPI)
     └──────────────────────────────────────────────────────────────►  behind an ALB, /health checks
                                                                                    │
 EventBridge schedule ──► ECS scheduled task (python -m insights.pipeline) ──► RDS PostgreSQL
```

| Piece | Why this one |
|---|---|
| S3 | cheap durable store for raw data and model artifacts |
| SageMaker Training | managed GPU fine-tuning; spot instances cut cost a lot; this is the "SageMaker" line in the JD |
| ECS Fargate + ALB | simplest way to run the FastAPI container without managing servers |
| RDS PostgreSQL | the SQL layer in production (SQLite is for local/dev) |
| EventBridge + ECS task | nightly batch scoring of new documents |

## 1. Train on SageMaker

`deploy/sagemaker_launch.py` starts a Hugging Face training job that runs `deploy/sagemaker_entry.py`
(which calls the same `run_training` used locally). Check the AWS docs for a currently supported
`transformers_version` / `pytorch_version` / `py_version` combination and update the launcher.

```bash
pip install sagemaker boto3
aws configure                      # or use an IAM role
python deploy/sagemaker_launch.py --role arn:aws:iam::<account>:role/<SageMakerRole> --bucket <your-bucket>
```

Download the result: `aws s3 cp s3://<bucket>/.../model.tar.gz . && tar -xzf model.tar.gz -C artifacts/emotion_model`

## 2. Build and push the serving image

```bash
aws ecr create-repository --repository-name insights-engine
aws ecr get-login-password | docker login --username AWS --password-stdin <account>.dkr.ecr.<region>.amazonaws.com
docker build --build-arg EXTRAS=dl -t insights-engine .         # EXTRAS=dl only for a transformer model
docker tag insights-engine <account>.dkr.ecr.<region>.amazonaws.com/insights-engine:latest
docker push <account>.dkr.ecr.<region>.amazonaws.com/insights-engine:latest
```

## 3. Run it

- ECS Fargate service, container port 8000, ALB target group health check on `/health`.
- Environment: `DB_URL=postgresql+psycopg2://user:pass@<rds-endpoint>:5432/insights` (store the password in Secrets Manager, not in the task definition).
- Give the task role read access to the model bucket if you load the model from S3 at start-up instead of baking it into the image.

## 4. Moving the SQL layer from SQLite to PostgreSQL

The SQL uses standard constructs (CTEs, window functions, `ON CONFLICT DO NOTHING`, keyset pagination),
but only SQLite is tested. Expected changes:

- `pip install psycopg2-binary`
- In `sql/schema.sql`: `created_at TEXT` → `TIMESTAMP`, `REAL` → `DOUBLE PRECISION`
- Pass `datetime` objects (not strings) for `created_at` in `pipeline.py`
- The `sqrt` shim in `db.py` is SQLite-only and is skipped automatically for other URLs

## Cost guard

Set an AWS Budget alert before creating anything. Stop the ECS service and RDS instance when you are not
demoing; a stopped-but-not-deleted RDS instance restarts itself after 7 days.
