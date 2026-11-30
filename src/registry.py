"""Operator-only Iris model lifecycle backed by SQLite."""
import argparse
from contextlib import closing
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import sqlite3

import joblib
from sklearn.datasets import load_iris


def verified_artifact(artifact):
    manifest = json.loads(artifact.with_suffix(".metrics.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("model_name") != "iris":
        raise ValueError("Unsupported model manifest")
    raw = artifact.read_bytes()
    if manifest["artifact"] != artifact.name or manifest["sha256"] != sha256(raw).hexdigest():
        raise ValueError("Model artifact checksum mismatch")
    if manifest["model_version"] != artifact.stem:
        raise ValueError("Invalid model version")
    model = joblib.load(io.BytesIO(raw))
    features = manifest["feature_schema"]
    if (not isinstance(features, list)
            or any(not isinstance(feature, str) or not feature.strip() for feature in features)
            or len(set(features)) != len(features)
            or features != load_iris().feature_names
            or len(features) != getattr(model, "n_features_in_", None)
            or not callable(getattr(model, "predict", None))):
        raise ValueError("Invalid feature schema")
    return model, manifest


class Registry:
    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)

    def connect(self):
        db = sqlite3.connect(self.root / "registry.sqlite3")
        db.row_factory = sqlite3.Row
        db.executescript("""
            CREATE TABLE IF NOT EXISTS versions (
                version TEXT PRIMARY KEY,
                manifest TEXT NOT NULL,
                registered_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS activations (
                sequence INTEGER PRIMARY KEY,
                version TEXT NOT NULL REFERENCES versions(version),
                activated_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
        """)
        db.execute("PRAGMA foreign_keys = ON")
        return db

    def validate(self, version):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", version):
            raise ValueError("Invalid model version identifier")

        artifact = self.root / f"{version}.joblib"
        if (artifact.resolve().parent != self.root
                or artifact.with_suffix(".metrics.json").resolve().parent != self.root):
            raise ValueError("Artifact or manifest escapes the registry directory")
        return verified_artifact(artifact)

    def register(self, version):
        _, manifest = self.validate(version)
        with closing(self.connect()) as db, db:
            db.execute("INSERT INTO versions(version, manifest) VALUES (?, ?)",
                       (version, json.dumps(manifest, sort_keys=True)))

    def activate(self, version=None):
        operation = "rollback" if version is None else "promotion"
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if version is None:
                row = db.execute("""
                    SELECT version FROM activations
                    WHERE version <> (SELECT version FROM activations ORDER BY sequence DESC LIMIT 1)
                    ORDER BY sequence DESC LIMIT 1
                """).fetchone()
                if row is None:
                    raise ValueError("No previous active version")
                version = row["version"]
            self.load_registered(db, version)
            if "operation" not in {row["name"] for row in db.execute("PRAGMA table_info(activations)")}:
                db.execute("ALTER TABLE activations ADD COLUMN operation TEXT CHECK (operation IN ('promotion', 'rollback'))")
            db.execute("INSERT INTO activations(version, operation) VALUES (?, ?)", (version, operation))
            return version

    def activation_history(self, limit):
        with closing(self.connect_readonly()) as db:
            columns = {row["name"] for row in db.execute("PRAGMA table_info(activations)")}
            operation = "operation" if "operation" in columns else "NULL AS operation"
            return [dict(row) for row in db.execute(
                f"SELECT sequence, version, activated_at, {operation} FROM activations ORDER BY sequence DESC LIMIT ?",
                (limit,),
            )]

    def load_registered(self, db, version):
        row = db.execute("SELECT manifest FROM versions WHERE version = ?", (version,)).fetchone()
        if row is None:
            raise ValueError("Unregistered model version")
        model, manifest = self.validate(version)
        if json.loads(row["manifest"]) != manifest:
            raise ValueError("Artifact manifest differs from registered metadata")
        return model, manifest

    def active(self):
        with closing(self.connect_readonly()) as db:
            row = db.execute("SELECT version FROM activations ORDER BY sequence DESC LIMIT 1").fetchone()
            if row is None:
                raise ValueError("No active model")
            return self.load_registered(db, row["version"])

    def active_version(self):
        with closing(self.connect_readonly()) as db:
            row = db.execute("SELECT version FROM activations ORDER BY sequence DESC LIMIT 1").fetchone()
            return row["version"] if row else None

    def connect_readonly(self):
        db = sqlite3.connect((self.root / "registry.sqlite3").as_uri() + "?mode=ro", uri=True)
        db.row_factory = sqlite3.Row
        return db

    def versions(self, *, read_only=False):
        with closing(self.connect_readonly() if read_only else self.connect()) as db:
            return [dict(row) for row in db.execute("""
                SELECT version, manifest, registered_at,
                    CASE
                        WHEN version = (SELECT version FROM activations ORDER BY sequence DESC LIMIT 1)
                            THEN 'active'
                        WHEN version IN (SELECT version FROM activations) THEN 'archived'
                        ELSE 'candidate'
                    END AS status
                FROM versions ORDER BY version
            """)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["register", "promote", "rollback", "list"])
    parser.add_argument("version", nargs="?")
    args = parser.parse_args()
    if (args.command in {"register", "promote"}) != (args.version is not None):
        parser.error("register and promote require exactly one version")
    registry = Registry(os.environ["MODEL_REGISTRY_DIR"])
    if args.command == "register":
        registry.register(args.version)
    elif args.command == "list":
        print(json.dumps(registry.versions(), indent=2))
    else:
        print(registry.activate(args.version))


if __name__ == "__main__":
    main()
