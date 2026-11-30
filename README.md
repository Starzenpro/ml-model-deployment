# ML Model Deployment Pipeline (End-to-End)

## Overview
This repository demonstrates an end-to-end machine learning workflow: training, evaluation, serialization, and production-ready serving using Docker and CI.

## Architecture
- Training: Python scripts (scikit-learn / PyTorch)
- Model serialization: joblib (sklearn) or TorchScript / ONNX (CV)
- API Layer: FastAPI exposing `/predict` and `/health`
- Containerization: Docker
- CI/CD: GitHub Actions (lint, tests, build)
- Model versioning: simple filename conventions or MLflow

## Quickstart (local)
1. Create virtual env
   python -m venv .venv && source .venv/bin/activate
2. Install
   pip install -r requirements.txt
3. Train & save a model (example)
   python src/train.py --out models/model_v1.joblib
4. Run API
   uvicorn src.app.main:app --reload
5. Predict
   POST /predict with JSON {"inputs":[[5.1,3.5,1.4,0.2]]} for the trained Iris model.

## Endpoints
- GET /health — returns service health and model metadata
- POST /predict — returns model predictions for given inputs

## MLOps Perspective
This repo demonstrates:
- Reproducible pipelines (train -> save -> serve)
- Automated CI for tests & lint
- Containerized serving for portability
- Evaluation metrics output for model validation

## Next steps / improvements
- Add monitoring (Prometheus + Grafana)
- Add model registry (MLflow)
- Add CV-specific conversion and model optimization (TorchScript/ONNX)

## Versioned Iris model

Run python -m src.train --out models/model_v1.joblib to generate a local
artifact and evaluation manifest. Use a new artifact filename for each
version, and point MODEL_PATH at the chosen version before startup. Keep
the artifact and manifest in a trusted, operator-controlled directory.
The checksum detects a mismatched artifact. It cannot establish provenance
if an attacker can replace both files.

GET /model/metadata returns the loaded version, evaluation and feature
schema. POST /predict supports batches and identifies the model version in
each response. GET /metrics reports per-process request counts and total
wall-clock latency, including failed prediction requests. These counters
reset on restart.

Set MODEL_REGISTRY_DIR to an operator-controlled directory containing trusted
Iris artifacts and manifests. Generate a version with python -m src.train --out
pointing to a .joblib file in that directory. Use python -m src.registry
with register VERSION, promote VERSION, list or rollback. CLI authorization
uses OS filesystem permissions. The API loads the active version on startup.
Restart the serving process to apply a promotion or rollback. Existing
workers continue to serve the version they loaded. Keep artifact and
registry writes restricted to the trusted operator.
