from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split


@dataclass
class TrainedModel:
    classifier: RandomForestClassifier
    class_labels: Dict[str, int]

    def predict_label_name(self, hsv_mean: Tuple[float, float, float]) -> str:
        label_idx = int(self.classifier.predict([hsv_mean])[0])
        index_to_name = {idx: name for name, idx in self.class_labels.items()}
        return index_to_name.get(label_idx, str(label_idx))


def train_model(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    random_state: int = 42,
    n_estimators: int = 100,
    test_size: float = 0.2,
) -> Tuple[TrainedModel, str]:
    """Train RandomForest on features/labels and return model and text report."""
    if features.size == 0:
        raise ValueError("No features provided for training.")

    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=test_size, random_state=random_state
    )

    clf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    report = classification_report(y_test, y_pred)

    return TrainedModel(clf, {}), report


def save_model(model: TrainedModel, class_labels: Dict[str, int], out_dir: Path) -> Path:
    """Save model and metadata to out_dir, return path to model file."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "rf_hsv_mean.joblib"
    meta_path = out_dir / "metadata.json"
    joblib.dump(model.classifier, model_path)
    meta = {"class_labels": class_labels}
    meta_path.write_text(json.dumps(meta, indent=2))
    return model_path


def load_model(model_dir: Path) -> TrainedModel:
    """Load model and metadata from model_dir."""
    model_path = model_dir / "rf_hsv_mean.joblib"
    meta_path = model_dir / "metadata.json"
    clf: RandomForestClassifier = joblib.load(model_path)
    class_labels: Dict[str, int] = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        class_labels = meta.get("class_labels", {})
    return TrainedModel(clf, class_labels)


