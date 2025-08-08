from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from .model import ModelConfig, compile_model, create_multi_task_model, create_single_task_model
from .utils import DatasetSpec, build_tf_dataset, save_metadata


def train(
    dataset_root: Path,
    out_dir: Path,
    image_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
    epochs: int = 10,
    learning_rate: float = 1e-4,
    validation_split: float = 0.2,
    seed: int = 42,
    expect_multitask: bool = False,
) -> None:
    train_ds, val_ds, spec = build_tf_dataset(
        dataset_root=dataset_root,
        image_size=image_size,
        batch_size=batch_size,
        validation_split=validation_split,
        seed=seed,
        expect_multitask=expect_multitask,
    )

    config = ModelConfig(image_size=image_size, base_trainable=False, learning_rate=learning_rate)
    if spec.multitask:
        model = create_multi_task_model(
            num_severity_classes=len(spec.severity_classes),
            num_body_parts=len(spec.body_part_classes or []),
            config=config,
        )
    else:
        model = create_single_task_model(num_severity_classes=len(spec.severity_classes), config=config)
    compile_model(model, learning_rate)

    out_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(out_dir / "best.keras"),
            monitor="val_loss",
            save_best_only=True,
        ),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)

    # Save model and metadata
    model.save(out_dir / "model.keras")
    save_metadata(out_dir, spec)

    # Evaluation on validation set for report
    # Accumulate predictions and true labels
    y_true_sev, y_pred_sev = [], []
    y_true_bp, y_pred_bp = [], []
    for batch in val_ds:
        images, labels = batch
        preds = model.predict(images, verbose=0)
        if spec.multitask:
            pred_sev = np.argmax(preds["severity"], axis=1)
            true_sev = np.argmax(labels["severity"].numpy(), axis=1)
            pred_bp = np.argmax(preds["body_part"], axis=1)
            true_bp = np.argmax(labels["body_part"].numpy(), axis=1)
            y_true_bp.extend(true_bp.tolist())
            y_pred_bp.extend(pred_bp.tolist())
        else:
            pred_sev = np.argmax(preds, axis=1)
            true_sev = np.argmax(labels.numpy(), axis=1)
        y_true_sev.extend(true_sev.tolist())
        y_pred_sev.extend(pred_sev.tolist())

    # Classification report and confusion matrix
    sev_report = classification_report(y_true_sev, y_pred_sev, target_names=spec.severity_classes)
    sev_cm = confusion_matrix(y_true_sev, y_pred_sev)
    (out_dir / "severity_report.txt").write_text(sev_report)
    np.savetxt(out_dir / "severity_confusion_matrix.csv", sev_cm, fmt="%d", delimiter=",")

    if spec.multitask and spec.body_part_classes:
        bp_report = classification_report(y_true_bp, y_pred_bp, target_names=spec.body_part_classes)
        bp_cm = confusion_matrix(y_true_bp, y_pred_bp)
        (out_dir / "body_part_report.txt").write_text(bp_report)
        np.savetxt(out_dir / "body_part_confusion_matrix.csv", bp_cm, fmt="%d", delimiter=",")

    print("Training complete. Artifacts saved to:", out_dir)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train fracture detector (single or multi-task)")
    p.add_argument("dataset", help="Path to dataset root. Single-task: <root>/<severity>/..., Multi-task: <root>/<body_part>/<severity>/...")
    p.add_argument("--output", "-o", default="fracture_artifacts", help="Output directory for model and reports")
    p.add_argument("--image-size", type=int, nargs=2, default=(224, 224), metavar=("H", "W"))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    p.add_argument("--val-split", type=float, default=0.2, help="Validation split fraction")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--multitask", action="store_true", help="Expect multi-task dataset layout (body part + severity)")
    return p


def main(argv=None) -> None:
    args = build_arg_parser().parse_args(argv)
    train(
        dataset_root=Path(args.dataset),
        out_dir=Path(args.output),
        image_size=tuple(args.image_size),
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
        validation_split=args.val_split,
        seed=args.seed,
        expect_multitask=bool(args.multitask),
    )


if __name__ == "__main__":
    main()


