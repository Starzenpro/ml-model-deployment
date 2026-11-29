import argparse
from datetime import datetime, timezone
from hashlib import sha256
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib
from sklearn.metrics import accuracy_score, classification_report
import json
from pathlib import Path

def main(out_path: str):
    dataset = load_iris()
    X, y = dataset.data, dataset.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, output_dict=True)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, out_path)
    metrics = {
        "model_name": "iris",
        "model_version": Path(out_path).stem,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "scikit-learn iris",
        "feature_schema": list(dataset.feature_names),
        "accuracy": acc,
        "report": report,
        "artifact": Path(out_path).name,
        "sha256": sha256(Path(out_path).read_bytes()).hexdigest(),
    }
    with open(Path(out_path).with_suffix('.metrics.json'), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved model to {out_path} with accuracy {acc}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", dest="out_path", default="models/model_v1.joblib")
    args = parser.parse_args()
    main(args.out_path)
