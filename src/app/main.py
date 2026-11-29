from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, FiniteFloat
from typing import Annotated, List, Any, Dict
import joblib
import os
import logging
import io
import json
from hashlib import sha256
from pathlib import Path
from threading import Lock
from time import perf_counter

app = FastAPI(title="ML Model Serving")

MODEL_PATH = os.environ.get("MODEL_PATH", "models/model_v1.joblib")

logger = logging.getLogger("uvicorn.error")

class PredictRequest(BaseModel):
    inputs: list[Annotated[list[FiniteFloat], Field(min_length=1, max_length=256)]] = Field(
        min_length=1, max_length=256
    )

class PredictResponse(BaseModel):
    predictions: List[Any]
    metadata: Dict[str, Any] = {}

_model = None
_manifest = None
_metrics_lock = Lock()
_metrics = {"requests": 0, "successful": 0, "failed": 0, "latency_seconds_sum": 0.0}


@app.middleware("http")
async def measure_inference(request, call_next):
    if request.method != "POST" or request.url.path != "/predict":
        return await call_next(request)
    started = perf_counter()
    success = False
    try:
        response = await call_next(request)
        success = response.status_code < 400
        return response
    finally:
        with _metrics_lock:
            _metrics["requests"] += 1
            _metrics["successful" if success else "failed"] += 1
            _metrics["latency_seconds_sum"] += perf_counter() - started


@app.get("/metrics")
def metrics():
    with _metrics_lock:
        return {**_metrics, "model_version": _manifest["model_version"] if _manifest else None}


@app.get("/model/metadata")
def model_metadata():
    if _manifest is None:
        raise HTTPException(status_code=503, detail="Model metadata unavailable")
    return _manifest

def load_model(path: str):
    global _model, _manifest
    _model, _manifest = None, None
    artifact = Path(path)
    manifest = json.loads(artifact.with_suffix(".metrics.json").read_text(encoding="utf-8"))
    artifact_bytes = artifact.read_bytes()
    if manifest["artifact"] != artifact.name or manifest["sha256"] != sha256(artifact_bytes).hexdigest():
        raise ValueError("Model artifact checksum mismatch")
    if not isinstance(manifest["model_version"], str) or not manifest["model_version"]:
        raise ValueError("Invalid model version")
    _model = joblib.load(io.BytesIO(artifact_bytes))
    _manifest = manifest
    return _model

@app.on_event("startup")
def startup_event():
    try:
        model = load_model(MODEL_PATH)
        logger.info(f"Loaded model from {MODEL_PATH}")
    except Exception as e:
        logger.exception("Failed to load model at startup")

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None, "model_path": MODEL_PATH}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    width = getattr(_model, "n_features_in_", len(req.inputs[0]))
    if any(len(row) != width for row in req.inputs):
        raise HTTPException(status_code=422, detail="Feature count does not match the model")
    predictions = _model.predict(req.inputs)
    preds = predictions.tolist() if hasattr(predictions, "tolist") else list(predictions)
    return PredictResponse(predictions=preds, metadata={"model_path": MODEL_PATH, "model_version": _manifest["model_version"] if _manifest else None})
