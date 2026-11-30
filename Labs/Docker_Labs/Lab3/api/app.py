"""FastAPI service: serves the latest Wine model and logs every prediction to Postgres."""
import json
import os
from pathlib import Path

import joblib
import psycopg
from fastapi import FastAPI, HTTPException
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

MODEL_DIR = Path(os.getenv("MODEL_DIR", "/models"))
DATABASE_URL = os.environ["DATABASE_URL"]

app = FastAPI(title="Wine classifier")

# Loaded model is cached here and swapped when the `latest` pointer changes,
# so a retrain is picked up without restarting or rebuilding the API.
_state = {"version": None, "model": None, "metrics": None}


def current_model():
    pointer = MODEL_DIR / "latest"
    if not pointer.exists():
        raise HTTPException(503, "No trained model found yet")
    version = int(pointer.read_text().strip())
    if version != _state["version"]:
        _state["model"] = joblib.load(MODEL_DIR / f"model_v{version}.joblib")
        _state["metrics"] = json.loads((MODEL_DIR / f"metrics_v{version}.json").read_text())
        _state["version"] = version
    return _state


def db():
    return psycopg.connect(DATABASE_URL, connect_timeout=3)


@app.on_event("startup")
def create_table():
    with db() as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS predictions (
                   id SERIAL PRIMARY KEY,
                   created_at TIMESTAMPTZ DEFAULT now(),
                   model_version INT NOT NULL,
                   features JSONB NOT NULL,
                   predicted_class TEXT NOT NULL
               )"""
        )


class PredictRequest(BaseModel):
    features: list[float] = Field(..., min_length=13, max_length=13,
                                  description="The 13 Wine features, in sklearn order")


@app.get("/health")
def health():
    status = {"model_loaded": (MODEL_DIR / "latest").exists()}
    try:
        with db() as conn:
            conn.execute("SELECT 1")
        status["db"] = "ok"
    except Exception as e:
        status["db"] = f"error: {e.__class__.__name__}"
    if not status["model_loaded"] or status["db"] != "ok":
        raise HTTPException(503, status)
    return {"status": "ok", **status}


@app.get("/model-info")
def model_info():
    return current_model()["metrics"]


@app.post("/predict")
def predict(req: PredictRequest):
    state = current_model()
    idx = int(state["model"].predict([req.features])[0])
    label = state["metrics"]["class_names"][idx]
    with db() as conn:
        conn.execute(
            "INSERT INTO predictions (model_version, features, predicted_class) VALUES (%s, %s, %s)",
            (state["version"], Jsonb(req.features), label),
        )
    return {"predicted_class": label, "model_version": state["version"]}


@app.get("/predictions")
def recent_predictions(limit: int = 10):
    with db() as conn:
        rows = conn.execute(
            "SELECT id, created_at, model_version, predicted_class FROM predictions "
            "ORDER BY id DESC LIMIT %s",
            (limit,),
        ).fetchall()
    return [
        {"id": r[0], "created_at": r[1].isoformat(), "model_version": r[2], "predicted_class": r[3]}
        for r in rows
    ]
