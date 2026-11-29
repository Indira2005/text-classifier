"""The web API."""
from typing import Annotated

from fastapi import FastAPI
from pydantic import BaseModel, Field, StringConstraints

from app.worker import celery_app, get_predictor, predict_batch

app = FastAPI(title="Emotion Classifier")
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1,
                                        max_length=2000)]


class PredictRequest(BaseModel):
    text: Text


class BatchRequest(BaseModel):
    texts: list[Text] = Field(min_length=1, max_length=1000)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictRequest):
    return get_predictor().predict([request.text])[0]


@app.post("/batch", status_code=202)
def create_batch(request: BatchRequest):
    task = predict_batch.delay(request.texts)  # queue it and return at once
    return {"task_id": task.id}


@app.get("/batch/{task_id}")
def get_batch(task_id: str):
    # Note: Celery also says PENDING for an id it has never seen.
    task = celery_app.AsyncResult(task_id)
    response = {"task_id": task_id, "status": task.status}
    if task.successful():
        response["results"] = task.result
    return response
