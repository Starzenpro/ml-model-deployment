# Iris model operations

**[Open the live Python app ↗](https://starzenpro-ml-platform.streamlit.app/)** · [Instant browser version](https://starzenpro.github.io/Starzenpro/#models)

Classify an Iris sample and measure drift against 150 reference observations. The [server app](cloud/streamlit_app.py) runs on Streamlit Community Cloud. If it is asleep, select the wake-up option and allow time for startup. Use sample data only. Temporary state can reset.

Train and activate a versioned random forest, send a prediction and inspect drift in the same dashboard. The demo uses scikit-learn’s Iris dataset, a SQLite model registry and a FastAPI worker.

![Model registry with active version, prediction output and two drift windows](docs/demo.jpg)

## Run locally

The launcher creates an isolated registry and removes it when you stop the server. Run these commands from the repository root in a Bash terminal with Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
```

Open the [operations dashboard](http://127.0.0.1:8080). Check that both the registered version and the worker show `model_v1`. Select **Run prediction** with the supplied feature row. The predicted class should be `0`.

## Read the monitoring results

The demo creates two 150-row windows. One uses the reference dataset. The other adds 10 to every feature to exercise the alert path. Compare their feature and prediction drift in **Drift history**. These checks measure distribution changes. They cannot tell you whether a prediction is correct without labels.

The request below uses sepal length, sepal width, petal length and petal width in centimetres.

```bash
curl -s http://127.0.0.1:8080/predict -H 'Content-Type: application/json' \
  -d '{"inputs":[[5.1,3.5,1.4,0.2]]}'
```

Run `python -m pytest -q` for the API, version registry, monitoring and demo tests. Use the persistent setup below to retain models after shutdown.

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
