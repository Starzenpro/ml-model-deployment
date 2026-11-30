from src.registry import Registry
from src.train import main as train
from contextlib import closing
import pytest


def test_history_preserves_legacy_rows_and_labels_new_events(tmp_path):
    from fastapi.testclient import TestClient
    from src.app.main import app

    registry = Registry(tmp_path)
    for version in ("first", "second"):
        train(str(tmp_path / f"{version}.joblib"))
        registry.register(version)
    with closing(registry.connect()) as db, db:
        db.execute("INSERT INTO activations(version) VALUES ('first')")
    assert registry.activation_history(10)[0]["operation"] is None
    registry.activate("second")
    registry.activate()
    from unittest.mock import patch
    with patch.dict("os.environ", {"MODEL_REGISTRY_DIR": str(tmp_path)}):
        client = TestClient(app)
        history = client.get("/model/activations").json()
        assert [(row["version"], row["operation"]) for row in history] == [
            ("first", "rollback"), ("second", "promotion"), ("first", None),
        ]
        assert client.get("/model/activations?limit=1").json() == history[:1]
        assert client.get("/model/activations?limit=101").status_code == 422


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
