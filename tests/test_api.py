from fastapi.testclient import TestClient
from src.app.main import app

client = TestClient(app)

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    j = r.json()
    assert "status" in j

def test_predict_response(monkeypatch):
    class Dummy:
        def predict(self, X):
            return [0 for _ in X]
    monkeypatch.setattr("src.app.main._model", Dummy())
    r = client.post("/predict", json={"inputs": [[1,2,3]]})
    assert r.status_code == 200
    assert r.json()["predictions"] == [0]


def test_trained_model_and_invalid_input(tmp_path, monkeypatch):
    from src.app import main
    from src.train import main as train

    artifact = tmp_path / "iris.joblib"
    train(str(artifact))
    monkeypatch.setattr(main, "MODEL_PATH", str(artifact))
    monkeypatch.setattr(main, "_model", None)
    with TestClient(app) as runtime:
        assert runtime.get("/health").json()["model_loaded"]
        response = runtime.post("/predict", json={"inputs": [[5.1, 3.5, 1.4, 0.2]]})
        assert response.status_code == 200
        assert response.json()["predictions"] == [0]
        for invalid in ([], [[5.1]], [["invalid", 3.5, 1.4, 0.2]], [[], [1]]):
            assert runtime.post("/predict", json={"inputs": invalid}).status_code == 422
