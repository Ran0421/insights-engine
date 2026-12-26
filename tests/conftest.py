import pytest

from insights.pipeline import run_pipeline
from insights.train import run_training


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("model") / "emotion_model"
    run_training("sklearn", "synthetic", str(out), n_synthetic=3000)
    return str(out)


@pytest.fixture(scope="session")
def pipeline_result(model_dir, tmp_path_factory):
    db_url = f"sqlite:///{tmp_path_factory.mktemp('db') / 'insights.db'}"
    res = run_pipeline(n_synthetic=2500, model_dir=model_dir, db_url=db_url, n_topics=6, chunk_size=900)
    res["db_url"] = db_url
    return res
