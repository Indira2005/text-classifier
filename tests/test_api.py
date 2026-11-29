from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.worker import predict_batch
from src.common import LABELS

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_predict():
    response = client.post("/predict", json={"text": "i feel glad today"})
    assert response.status_code == 200
    body = response.json()
    assert body["label"] in LABELS
    assert 0 <= body["confidence"] <= 1


def test_blank_text_is_rejected():
    assert client.post("/predict", json={"text": "   "}).status_code == 422


def test_too_long_text_is_rejected():
    assert client.post("/predict", json={"text": "a" * 2001}).status_code == 422


def test_empty_batch_is_rejected():
    assert client.post("/batch", json={"texts": []}).status_code == 422


def test_batch_is_queued():
    # Redis is faked here, so this checks only the API side.
    with patch("app.main.predict_batch.delay") as delay:
        delay.return_value.id = "abc"
        response = client.post("/batch", json={"texts": ["hello"]})
    assert response.status_code == 202
    assert response.json() == {"task_id": "abc"}


def test_worker_task():
    assert len(predict_batch.run(["i feel glad", "i feel scared"])) == 2
