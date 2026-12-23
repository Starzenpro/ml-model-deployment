from demo import prepare
from src.registry import Registry
from src.monitor import history


def test_demo(tmp_path):
    prepare(tmp_path)
    registry = Registry(tmp_path)
    assert registry.active_version() == "model_v1"
    shifted, reference = history(registry, 2)
    assert shifted["feature_status"] != reference["feature_status"]
    assert shifted["observation_count"] == 150
