from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


def compute_hsv_mean(image_bgr: np.ndarray) -> Tuple[float, float, float]:
    """Compute mean HSV from a BGR image.

    Returns a tuple (H, S, V) of mean values.
    """
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    mean_h, mean_s, mean_v, _ = cv2.mean(hsv)
    return float(mean_h), float(mean_s), float(mean_v)


def load_dataset_features(
    dataset_root: Path,
    class_labels: Dict[str, int],
) -> Tuple[np.ndarray, np.ndarray, List[Path]]:
    """Load all images under dataset_root/class and compute HSV mean features.

    Returns (features, labels, image_paths) where:
    - features: np.ndarray of shape (N, 3)
    - labels: np.ndarray of shape (N,)
    - image_paths: list of corresponding Path objects for traceability
    """
    features: List[Tuple[float, float, float]] = []
    labels: List[int] = []
    paths: List[Path] = []

    for class_name, class_id in class_labels.items():
        class_dir = dataset_root / class_name
        if not class_dir.exists():
            continue
        for file_path in sorted(class_dir.iterdir()):
            if not file_path.is_file():
                continue
            image = cv2.imread(str(file_path))
            if image is None:
                # Skip unreadable images
                continue
            features.append(compute_hsv_mean(image))
            labels.append(class_id)
            paths.append(file_path)

    if not features:
        return np.empty((0, 3), dtype=np.float32), np.empty((0,), dtype=np.int64), paths

    return np.asarray(features, dtype=np.float32), np.asarray(labels, dtype=np.int64), paths


