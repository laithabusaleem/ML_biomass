from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2

from .data import compute_hsv_mean
from .model import TrainedModel


def predict_image_file(model: TrainedModel, image_path: Path) -> Tuple[str, Tuple[float, float, float]]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {image_path}")
    hsv_mean = compute_hsv_mean(image)
    label_name = model.predict_label_name(hsv_mean)
    return label_name, hsv_mean


