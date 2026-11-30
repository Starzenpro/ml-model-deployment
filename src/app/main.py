from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, FiniteFloat
from typing import Annotated, List, Any, Dict
import joblib
import os
import logging
import json
import sqlite3



from pathlib import Path
from src.registry import Registry, verified_artifact
from src.monitor import history
from threading import Lock
from time import perf_counter

app = FastAPI(title="ML Model Serving")
web = Path(__file__).with_name("web")
app.mount("/assets", StaticFiles(directory=web), name="dashboard_assets")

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
    root = os.getenv("MODEL_REGISTRY_DIR")
    _model, _manifest = Registry(root).active() if root else verified_artifact(Path(path))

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
    serving_version = _manifest["model_version"] if _manifest else None
    root = os.getenv("MODEL_REGISTRY_DIR")
    registered_version = None
    registry_status = "unconfigured"
    if root:
        try:
            registered_version = Registry(root).active_version()
            registry_status = "available"
        except (OSError, sqlite3.Error):
            registry_status = "unavailable"
    return {"status": "ok", "model_loaded": _model is not None, "model_path": MODEL_PATH,
            "serving_version": serving_version, "registered_active_version": registered_version,
            "registry_status": registry_status,
            "restart_required": registry_status == "available" and serving_version != registered_version}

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


@app.get("/monitoring/drift")
def drift_history(limit: Annotated[int, Query(ge=1, le=100)] = 20):
    root = os.getenv("MODEL_REGISTRY_DIR")
    if not root:
        raise HTTPException(503, "Model registry unavailable")
    try:
        return history(Registry(root), limit)
    except (OSError, sqlite3.Error):
        raise HTTPException(503, "Drift history unavailable") from None


@app.get("/model/versions")
def model_versions():
    root = os.getenv("MODEL_REGISTRY_DIR")
    if not root:
        return []
    try:
        return [{**row, "manifest": json.loads(row["manifest"])} for row in Registry(root).versions(read_only=True)]
    except (OSError, sqlite3.Error):
        raise HTTPException(503, "Model registry unavailable") from None


@app.get("/model/activations")
def model_activations(limit: Annotated[int, Query(ge=1, le=100)] = 20):
    root = os.getenv("MODEL_REGISTRY_DIR")
    if not root:
        return []
    try:
        return Registry(root).activation_history(limit)
    except (OSError, sqlite3.Error):
        raise HTTPException(503, "Model activation history unavailable") from None


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(web / "index.html")
