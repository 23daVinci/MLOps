"""Train a Wine classifier and save it as a new version in the shared model volume.

Layout of MODEL_DIR (a Docker named volume):
    model_v1.joblib, metrics_v1.json, model_v2.joblib, ...
    latest            <- text file holding the current version number
"""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

MODEL_DIR = Path(os.getenv("MODEL_DIR", "/models"))
N_ESTIMATORS = int(os.getenv("N_ESTIMATORS", "100"))
SEED = int(os.getenv("SEED", "42"))


def next_version() -> int:
    versions = [int(p.stem.split("_v")[1]) for p in MODEL_DIR.glob("model_v*.joblib")]
    return max(versions, default=0) + 1


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    wine = load_wine()
    X_train, X_test, y_train, y_test = train_test_split(
        wine.data, wine.target, test_size=0.2, random_state=SEED, stratify=wine.target
    )

    model = RandomForestClassifier(n_estimators=N_ESTIMATORS, random_state=SEED)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    version = next_version()
    metrics = {
        "version": version,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "params": {"n_estimators": N_ESTIMATORS, "seed": SEED},
        "accuracy": round(accuracy_score(y_test, preds), 4),
        "f1_macro": round(f1_score(y_test, preds, average="macro"), 4),
        "feature_names": list(wine.feature_names),
        "class_names": [str(c) for c in wine.target_names],
    }

    joblib.dump(model, MODEL_DIR / f"model_v{version}.joblib")
    (MODEL_DIR / f"metrics_v{version}.json").write_text(json.dumps(metrics, indent=2))

    # Update the pointer last, atomically, so the API never sees a half-written version.
    tmp = MODEL_DIR / "latest.tmp"
    tmp.write_text(str(version))
    tmp.replace(MODEL_DIR / "latest")

    print(f"Trained model v{version}: accuracy={metrics['accuracy']} f1={metrics['f1_macro']}")


if __name__ == "__main__":
    main()
