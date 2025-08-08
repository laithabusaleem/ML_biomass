from __future__ import annotations

from typing import Optional

import cv2

from .data import compute_hsv_mean
from .model import TrainedModel


def run_webcam_classification(model: TrainedModel, *, window_name: str = "Classification") -> None:
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError("Unable to open webcam.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            hsv_mean = compute_hsv_mean(frame)
            label_name = model.predict_label_name(hsv_mean)

            cv2.putText(
                frame,
                f"Predicted: {label_name}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(window_name, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


