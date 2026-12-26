PY ?= python
export PYTHONPATH := src

install:        ## core deps
	pip install -r requirements.txt pytest httpx

install-dl:     ## deep-learning deps (transformer fine-tuning, GoEmotions)
	pip install -r requirements-dl.txt

train-baseline: ## offline demo model on synthetic data
	$(PY) -m insights.train --backend sklearn --dataset synthetic --out artifacts/emotion_model

train-baseline-goemotions:
	$(PY) -m insights.train --backend sklearn --dataset goemotions --out artifacts/baseline_goemotions

train-transformer: ## fine-tune DistilBERT on GoEmotions (GPU recommended; ~minutes on a T4)
	$(PY) -m insights.train --backend transformer --dataset goemotions --out artifacts/emotion_model --epochs 3

pipeline:       ## ingest -> predict -> topics -> SQL -> report
	$(PY) -m insights.pipeline --n-synthetic 5000

serve:
	$(PY) -m uvicorn insights.api:app --port 8000 --reload

test:
	$(PY) -m pytest -q

docker-build:
	docker build -t insights-engine .

docker-run:
	docker run --rm -p 8000:8000 insights-engine
