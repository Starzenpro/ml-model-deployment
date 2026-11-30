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

`GET /health` reports the worker's serving version and the version registered
active. When they differ, restart that serving generation and check health
before sending it traffic. Each prediction identifies the version actually used.

Run `python -m src.monitor models model_v1 rows.json WINDOW_START WINDOW_END`
with an existing registry, a JSON array of feature rows in manifest order,
and ISO 8601 timestamps with offsets in a completed window.
`GET /monitoring/drift` reads the latest stored reports. Use the Iris reference
rows for a normal synthetic run and add 10 to each feature for a shifted run.
Reports include feature quantiles and two-sample KS distance with a 0.25
threshold, plus prediction counts and total variation distance with a 0.20
threshold. The demonstration uses descriptive cutoffs and a 30-row minimum.
It does not estimate accuracy or other labeled performance metrics.

Open the API root for the operations dashboard. It reads registry and serving
versions, evaluation accuracy, request metrics and persisted drift reports.
The prediction form accepts single rows and batches in the same JSON format
as the serving API.

The dashboard uses `GET /model/activations` to show promotion and rollback
events in descending sequence order. The API accepts a limit of 1 to 100.
Events written before operation labels were introduced remain visible as
unclassified historical activations. The operator CLI records the operation
on the next successful promotion or rollback.
