from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import tensorflow as tf

from .utils import DatasetSpec, load_metadata, preprocess_for_model, read_image_to_rgb


def load_model(model_dir: Path) -> tf.keras.Model:
    return tf.keras.models.load_model(model_dir / "model.keras")


def predict_image(model_dir: Path, image_path: Path, image_size: Tuple[int, int] = (224, 224)) -> Dict[str, object]:
    spec: DatasetSpec = load_metadata(model_dir)
    model = load_model(model_dir)

    img = read_image_to_rgb(image_path, image_size)
    x = preprocess_for_model(img)
    x = np.expand_dims(x, axis=0)

    outputs = model.predict(x, verbose=0)
    result: Dict[str, object] = {}

    def top1(probs: np.ndarray, labels: list[str]) -> Tuple[str, float]:
        idx = int(np.argmax(probs))
        return labels[idx], float(probs[idx])

    if spec.multitask:
        sev_label, sev_conf = top1(outputs["severity"][0], spec.severity_classes)
        bp_label, bp_conf = top1(outputs["body_part"][0], spec.body_part_classes or [])
        result.update({
            "severity": {"label": sev_label, "confidence": sev_conf},
            "body_part": {"label": bp_label, "confidence": bp_conf},
        })
    else:
        sev_label, sev_conf = top1(outputs[0], spec.severity_classes)
        result.update({"severity": {"label": sev_label, "confidence": sev_conf}})

    return result


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Predict fracture severity (and optionally body part) from a single image")
    p.add_argument("model_dir", help="Directory containing model.keras and metadata.json")
    p.add_argument("image", help="Path to input image (JPG/PNG/TIFF/BMP or DICOM .dcm)")
    p.add_argument("--image-size", type=int, nargs=2, default=(224, 224), metavar=("H", "W"))
    return p


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    res = predict_image(Path(args.model_dir), Path(args.image), tuple(args.image_size))
    if "body_part" in res:
        print(f"Body part: {res['body_part']['label']} (conf: {res['body_part']['confidence']:.3f})")
    print(f"Fracture severity: {res['severity']['label']} (conf: {res['severity']['confidence']:.3f})")


if __name__ == "__main__":
    main()


