# Serving image for the Insights API (sklearn baseline or a transformer saved in artifacts/).
# For a transformer model, build with:  docker build --build-arg EXTRAS=dl -t insights-engine .
FROM python:3.11-slim

ARG EXTRAS=""
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src \
    MODEL_DIR=/app/artifacts/emotion_model DB_URL=sqlite:////app/data/insights.db

WORKDIR /app
COPY requirements.txt requirements-dl.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
 && if [ "$EXTRAS" = "dl" ]; then \
      pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
      && pip install --no-cache-dir -r requirements-dl.txt; \
    fi

COPY src ./src
COPY sql ./sql
COPY artifacts ./artifacts

RUN useradd --create-home appuser && mkdir -p /app/data && chown -R appuser /app/data
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "insights.api:app", "--host", "0.0.0.0", "--port", "8000"]
