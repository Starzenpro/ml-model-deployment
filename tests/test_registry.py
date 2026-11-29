from src.registry import Registry
from src.train import main as train
import pytest


def test_registry_validates_promotes_rolls_back_and_reopens(tmp_path):
    for version in ("iris-v1", "iris-v2", "iris-v3"):
        train(str(tmp_path / f"{version}.joblib"))
    registry = Registry(tmp_path)
    for version in ("iris-v1", "iris-v2", "iris-v3"):
        registry.register(version)
    registry.activate("iris-v1")
    registry.activate("iris-v2")
    (tmp_path / "iris-v3.joblib").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        registry.activate("iris-v3")
    assert Registry(tmp_path).active()[1]["model_version"] == "iris-v2"
    assert registry.activate() == "iris-v1"
    assert {row["version"]: row["status"] for row in registry.versions()} == {
        "iris-v1": "active", "iris-v2": "archived", "iris-v3": "candidate",
    }
    model, manifest = Registry(tmp_path).active()
    assert manifest["model_version"] == "iris-v1"
    assert model.predict([[5.1, 3.5, 1.4, 0.2]]).tolist() == [0]
