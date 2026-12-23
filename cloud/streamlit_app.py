from datetime import datetime, timedelta, timezone
import os
import tempfile
import streamlit as st
from backend import Backend, header


@st.cache_resource
def start():
    from demo import prepare
    from src.registry import Registry
    directory = tempfile.TemporaryDirectory()
    os.environ["MODEL_REGISTRY_DIR"] = directory.name
    prepare(directory.name)
    from src.app.main import app
    return Backend(app), Registry(directory.name), directory


header("Iris model operations", "Train, register and serve an Iris classifier at startup. Compare a sample prediction with distribution changes across 150 observations.")
api, registry, directory = start()
status = api.request("/health")
st.success(f"Serving {status['serving_version']} · Active registry version {status['registered_active_version']}")
with st.form("features"):
    cols = st.columns(2)
    values = [cols[i % 2].number_input(label+" (cm)", 0., 20., v, .1)
              for i, (label, v) in enumerate(zip(["Sepal length", "Sepal width", "Petal length", "Petal width"], [5.1, 3.5, 1.4, .2]))]
    st.form_submit_button("Run prediction", type="primary")
result = api.request("/predict", {"inputs": [values]})
st.metric("Predicted species", ["Setosa", "Versicolor", "Virginica"][result["predictions"][0]])
st.subheader("Drift monitoring")
shift = st.slider("Add to every reference measurement (cm)", 0., 10., 1., .1)
if st.button("Measure drift"):
    from src.monitor import monitor
    from sklearn.datasets import load_iris
    end = datetime.now(timezone.utc)
    report = monitor(registry, "model_v1", (load_iris().data + shift).tolist(), end - timedelta(hours=1), end)
    st.json(report)
history = api.request("/monitoring/drift?limit=5")
st.dataframe([{k: r[k] for k in ("window_end", "feature_status", "prediction_status", "prediction_distance")} for r in history])
with st.expander("Registry and live worker metrics"):
    st.json(api.request("/model/versions"))
    st.json(api.request("/metrics"))
