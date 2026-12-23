"""Run the Iris API with a disposable registry and two monitoring windows."""
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from sklearn.datasets import load_iris
import uvicorn

from src.monitor import monitor
from src.registry import Registry
from src.train import main as train


def prepare(root):
    version = "model_v1"
    train(str(Path(root) / f"{version}.joblib"))
    registry = Registry(root)
    registry.register(version)
    registry.activate(version)
    end = datetime.now(timezone.utc).replace(microsecond=0)
    for offset, shift in [(1, 0), (0, 10)]:
        stop = end - timedelta(hours=offset)
        rows = (load_iris().data + shift).tolist()
        monitor(registry, version, rows, stop - timedelta(hours=1), stop)


if __name__ == "__main__":
    with TemporaryDirectory() as root:
        os.environ["MODEL_REGISTRY_DIR"] = root
        prepare(root)
        uvicorn.run("src.app.main:app", host="127.0.0.1", port=8080)
