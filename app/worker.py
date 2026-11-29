"""Celery worker: does big batches in the background. Redis holds the queue."""
import os
from functools import lru_cache

from celery import Celery

from src.predictor import Predictor

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
celery_app = Celery("worker", broker=REDIS_URL, backend=REDIS_URL)


@lru_cache(maxsize=1)  # load the model once, then reuse it
def get_predictor():
    return Predictor(os.getenv("MODEL_DIR", "models/best"))


@celery_app.task(name="predict_batch")
def predict_batch(texts):
    return get_predictor().predict(texts)
