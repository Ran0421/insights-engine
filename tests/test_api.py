import pytest
from fastapi.testclient import TestClient

from insights.api import create_app


@pytest.fixture()
def client(model_dir, pipeline_result):
    with TestClient(create_app(model_dir=model_dir, db_url=pipeline_result["db_url"])) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_returns_labels_scores_and_latency(client):
    r = client.post("/predict", json={"texts": ["Regarding the delivery: is infuriating.", "Regarding the price: made my day."]})
    assert r.status_code == 200
    body = r.json()
    assert len(body["predictions"]) == 2
    assert body["predictions"][0]["emotions"][0]["label"] == "anger"
    assert body["predictions"][1]["emotions"][0]["label"] == "joy"
    assert body["latency_ms"] >= 0


@pytest.mark.parametrize("payload", [{"texts": []}, {"texts": [""]}, {"texts": ["x"] * 65}, {}])
def test_predict_validates_input(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_metrics_counts_requests(client):
    client.post("/predict", json={"texts": ["hello there"]})
    m = client.get("/metrics").json()
    assert m["requests"] == 1 and m["documents"] == 1


def test_insight_endpoints(client):
    spikes = client.get("/insights/spikes", params={"z_min": 3, "limit": 3}).json()
    assert spikes[0]["emotion"] == "anger"
    trend = client.get("/insights/trend", params={"emotion": "anger"}).json()
    assert trend and "ma_7d" in trend[0]
    assert trend[0]["wow_change"] is None            # NaN is serialised as null, not invalid JSON
    assert client.get("/insights/negative-topics").status_code == 200


def test_insights_404_when_no_pipeline_run(model_dir, tmp_path):
    with TestClient(create_app(model_dir=model_dir, db_url=f"sqlite:///{tmp_path / 'empty.db'}")) as c:
        assert c.get("/insights/spikes").status_code == 404
