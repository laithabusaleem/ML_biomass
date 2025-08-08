from __future__ import annotations

import argparse
from pathlib import Path

from . import config
from .data import load_dataset_features
from .model import load_model, save_model, train_model, TrainedModel
from .predict import predict_image_file
from .webcam import run_webcam_classification


def _resolve_labels(dataset: Path, infer: bool, default: bool):
    if infer:
        return config.infer_class_labels_from_subfolders(dataset)
    if default:
        return config.DEFAULT_CLASS_LABELS
    # Fall back to infer for convenience
    return config.infer_class_labels_from_subfolders(dataset)


def cmd_train(args) -> None:
    dataset = Path(args.dataset).expanduser()
    labels = _resolve_labels(dataset, args.infer_labels, args.use_default_labels)
    features, targets, _ = load_dataset_features(dataset, labels)
    model, report = train_model(
        features,
        targets,
        random_state=args.random_state,
        n_estimators=args.n_estimators,
        test_size=args.test_size,
    )
    # Store labels inside model metadata when saving
    model.class_labels = labels
    out_dir = Path(args.output).expanduser()
    save_model(model, labels, out_dir)
    print("Model saved to:", out_dir)
    print("\nEvaluation report:\n")
    print(report)


def cmd_predict(args) -> None:
    model_dir = Path(args.model_dir).expanduser()
    model: TrainedModel = load_model(model_dir)
    image_path = Path(args.image).expanduser()
    label, hsv_mean = predict_image_file(model, image_path)
    print(f"File: {image_path}")
    print(f"Predicted label: {label}")
    print(f"HSV mean: {hsv_mean}")


def cmd_webcam(args) -> None:
    model_dir = Path(args.model_dir).expanduser()
    model: TrainedModel = load_model(model_dir)
    run_webcam_classification(model)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="image-detector", description="HSV+RandomForest image classifier")
    sub = p.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train a model from a dataset of class folders")
    p_train.add_argument("dataset", help="Path to dataset root containing class subfolders")
    p_train.add_argument("--output", "-o", default=str(config.ensure_artifacts_dir()), help="Output directory for model artifacts")
    p_train.add_argument("--infer-labels", action="store_true", help="Infer labels from dataset subfolders")
    p_train.add_argument("--use-default-labels", action="store_true", help="Use default labels {biomass, other_waste, nothing}")
    p_train.add_argument("--random-state", type=int, default=42)
    p_train.add_argument("--n-estimators", type=int, default=100)
    p_train.add_argument("--test-size", type=float, default=0.2)
    p_train.set_defaults(func=cmd_train)

    p_predict = sub.add_parser("predict", help="Predict a single image file")
    p_predict.add_argument("model_dir", help="Directory that contains rf_hsv_mean.joblib and metadata.json")
    p_predict.add_argument("image", help="Path to an image file")
    p_predict.set_defaults(func=cmd_predict)

    p_webcam = sub.add_parser("webcam", help="Run webcam live classification; press q to quit")
    p_webcam.add_argument("model_dir", help="Directory that contains rf_hsv_mean.joblib and metadata.json")
    p_webcam.set_defaults(func=cmd_webcam)

    return p


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()


