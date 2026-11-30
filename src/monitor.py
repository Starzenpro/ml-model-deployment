"""Operator-run drift monitoring against the reproducible Iris reference."""
import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp
from sklearn.datasets import load_iris

from src.registry import Registry


def monitor(registry, version, observations, start, end):
    if start.utcoffset() is None or end.utcoffset() is None or not start < end <= datetime.now(timezone.utc):
        raise ValueError("Expected a completed timezone-aware window")
    iris = load_iris()
    if (not isinstance(observations, list) or not 1 <= len(observations) <= 10000
            or any(not isinstance(row, list) or len(row) != len(iris.feature_names)
                   or any(type(value) not in (int, float) or not -1e6 <= value <= 1e6 for value in row)
                   for row in observations)):
        raise ValueError("Expected 1 to 10000 bounded numeric Iris rows")
    observed = np.asarray(observations)
    with closing(registry.connect_readonly()) as db:
        model, manifest = registry.load_registered(db, version)
    if manifest["model_name"] != "iris" or manifest["feature_schema"] != list(iris.feature_names):
        raise ValueError("Baseline schema does not match the model")
    baseline = iris.data
    enough = len(observed) >= 30
    features = {}
    quantiles = [0, .25, .5, .75, 1]
    for index, name in enumerate(iris.feature_names):
        reference, sample = baseline[:, index], observed[:, index]
        features[name] = {
            "baseline_quantiles": np.quantile(reference, quantiles).tolist(),
            "observed_quantiles": np.quantile(sample, quantiles).tolist(),
            "ks_distance": float(ks_2samp(reference, sample).statistic) if enough else None,
        }
    reference_counts = Counter(map(str, model.predict(baseline)))
    observed_counts = Counter(map(str, model.predict(observed)))
    prediction_distance = None
    feature_status = prediction_status = "insufficient_samples"
    if enough:
        prediction_distance = sum(abs(reference_counts[k] / len(baseline) - observed_counts[k] / len(observed))
                                  for k in reference_counts.keys() | observed_counts.keys()) / 2
        prediction_status = "drift" if prediction_distance >= .20 else "within_threshold"
        feature_status = "drift" if any(row["ks_distance"] >= .25 for row in features.values()) else "within_threshold"
    report = {
        "model_version": version, "artifact_sha256": manifest["sha256"],
        "window_start": start.astimezone(timezone.utc).isoformat(),
        "window_end": end.astimezone(timezone.utc).isoformat(),
        "baseline_count": len(baseline), "observation_count": len(observed), "features": features,
        "feature_status": feature_status, "feature_threshold": .25,
        "baseline_prediction_counts": reference_counts, "observed_prediction_counts": observed_counts,
        "prediction_distance": prediction_distance, "prediction_threshold": .20, "prediction_status": prediction_status,
        "performance_status": "not_measured",
    }
    with closing(registry.connect()) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS drift_reports (
            id INTEGER PRIMARY KEY, model_version TEXT NOT NULL REFERENCES versions(version), report TEXT NOT NULL
        )""")
        report_id = db.execute("INSERT INTO drift_reports(model_version, report) VALUES (?, ?)",
                               (version, json.dumps(report, allow_nan=False))).lastrowid
    return {"id": report_id, **report}


def history(registry, limit):
    with closing(registry.connect_readonly()) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'drift_reports'").fetchone():
            return []
        rows = db.execute("SELECT id, report FROM drift_reports ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [{"id": row["id"], **json.loads(row["report"])} for row in rows]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry")
    parser.add_argument("version")
    parser.add_argument("observations", type=Path)
    parser.add_argument("window_start", type=datetime.fromisoformat)
    parser.add_argument("window_end", type=datetime.fromisoformat)
    args = parser.parse_args()
    if args.observations.stat().st_size > 2_000_000:
        parser.error("Observation file exceeds 2 MB")
    print(json.dumps(monitor(Registry(args.registry), args.version,
                             json.loads(args.observations.read_text(encoding="utf-8")),
                             args.window_start, args.window_end), indent=2))
