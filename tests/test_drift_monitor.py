from datetime import datetime, timedelta, timezone

import pytest
from sklearn.datasets import load_iris

from src.monitor import history, monitor
from src.registry import Registry
from src.train import main as train


def test_persisted_drift_distinguishes_input_prediction_and_performance(tmp_path):
    train(str(tmp_path / "candidate.joblib"))
    registry = Registry(tmp_path)
    registry.register("candidate")
    registry.activate("candidate")
    assert registry.active_version() == "candidate"
    source = load_iris().data
    end = datetime.now(timezone.utc)
    start = end - timedelta(hours=1)

    normal = monitor(registry, "candidate", source.tolist(), start, end)
    assert normal["feature_status"] == normal["prediction_status"] == "within_threshold"
    shifted = monitor(registry, "candidate", (source + 10).tolist(), start, end)
    assert shifted["feature_status"] == shifted["prediction_status"] == "drift"
    assert shifted["performance_status"] == "not_measured"
    small = monitor(registry, "candidate", source[:5].tolist(), start, end)
    assert small["feature_status"] == small["prediction_status"] == "insufficient_samples"
    with pytest.raises(ValueError):
        monitor(registry, "candidate", [[float("nan"), 2, 3, 4]], start, end)
    assert history(Registry(tmp_path), 2) == [small, shifted]
