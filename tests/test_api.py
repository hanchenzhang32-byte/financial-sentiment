import json
import os

import pytest

from app.app import create_app
from src.data import RESULTS_DIR, ROOT


def model_available():
    if os.environ.get("MODEL_DIR"):
        return True
    best = RESULTS_DIR / "best_model.json"
    return best.exists() and (ROOT / json.loads(best.read_text())["model_dir"]).exists()


needs_model = pytest.mark.skipif(not model_available(), reason="train a model first (scripts/03, 05)")


class FakePredictor:
    """Lets us test the API quickly without loading a real model."""

    def predict(self, sentence):
        return {"label": "neutral", "probabilities": {"negative": 0.1, "neutral": 0.8, "positive": 0.1}}


@pytest.fixture
def fake_client():
    return create_app(FakePredictor()).test_client()


def test_predict_returns_label_and_probabilities(fake_client):
    r = fake_client.post("/predict", json={"sentence": "The company was founded in 1990 ."})
    assert r.status_code == 200
    assert r.get_json()["label"] == "neutral"


@pytest.mark.parametrize("body", [{}, {"sentence": ""}, {"sentence": 42}, {"text": "wrong key"}])
def test_bad_input_gives_400(fake_client, body):
    assert fake_client.post("/predict", json=body).status_code == 400


def test_health(fake_client):
    assert fake_client.get("/health").get_json() == {"status": "ok"}


@pytest.fixture(scope="module")
def predictor():
    from src.predict import SentimentPredictor
    return SentimentPredictor()


@needs_model
def test_real_prediction_function(predictor):
    out = predictor.predict("Operating profit rose to EUR 13.1 mn from EUR 8.7 mn .")
    assert out["label"] in {"negative", "neutral", "positive"}
    assert abs(sum(out["probabilities"].values()) - 1) < 1e-3
    assert out["label"] == "positive"
    assert predictor.predict("Net sales fell by 30 % and the company cut 200 jobs .")["label"] == "negative"


@needs_model
def test_real_api(predictor):
    client = create_app(predictor).test_client()
    r = client.post("/predict", json={"sentence": "The company is based in Helsinki ."})
    body = r.get_json()
    assert r.status_code == 200
    assert set(body["probabilities"]) == {"negative", "neutral", "positive"}


@needs_model
def test_predict_rejects_empty(predictor):
    with pytest.raises(ValueError):
        predictor.predict("  ")
