from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

try:
    import pydicom
    from pydicom.pixel_data_handlers.util import apply_voi_lut
except Exception:  # pragma: no cover - optional dependency during read time
    pydicom = None  # type: ignore


ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".dcm"}


def is_dicom(path: Path) -> bool:
    return path.suffix.lower() == ".dcm"


def read_image_to_rgb(path: Path, image_size: Tuple[int, int]) -> np.ndarray:
    """Read an image (JPG/PNG/BMP/TIFF or DICOM) and return RGB uint8 array of shape (H, W, 3)."""
    if is_dicom(path):
        if pydicom is None:
            raise ImportError("pydicom not installed. Install with `pip install pydicom`.")
        ds = pydicom.dcmread(str(path))
        arr = ds.pixel_array
        if hasattr(ds, "PhotometricInterpretation") and ds.PhotometricInterpretation == "MONOCHROME1":
            arr = np.max(arr) - arr
        # VOI LUT for proper windowing
        try:
            arr = apply_voi_lut(arr, ds)
        except Exception:
            pass
        arr = arr.astype(np.float32)
        arr = arr - np.min(arr)
        denom = (np.max(arr) - np.min(arr)) or 1.0
        arr = (arr / denom * 255.0).astype(np.uint8)
        img = Image.fromarray(arr)
        img = img.convert("RGB")
    else:
        img = Image.open(str(path)).convert("RGB")

    img = ImageOps.exif_transpose(img)
    img = img.resize(image_size, Image.BILINEAR)
    return np.array(img, dtype=np.uint8)


def preprocess_for_model(img_rgb: np.ndarray) -> np.ndarray:
    """Preprocess to float32 [0,1] then EfficientNet normalization."""
    x = img_rgb.astype(np.float32) / 255.0
    return x


@dataclass
class DatasetSpec:
    severity_classes: List[str]
    body_part_classes: Optional[List[str]] = None
    multitask: bool = False


def discover_dataset(dataset_root: Path, expect_multitask: bool) -> DatasetSpec:
    """Discover classes from folder structure.

    - Single-task expected: dataset_root/<severity>/{images}
    - Multi-task expected:  dataset_root/<body_part>/<severity>/{images}
    """
    parts = [p for p in dataset_root.iterdir() if p.is_dir()]
    # Check if subfolders under root are body parts (contain class subfolders)
    multitask = False
    severity_set = set()
    body_parts: List[str] = []
    for part_dir in parts:
        sub = [c for c in part_dir.iterdir() if c.is_dir()]
        if sub:
            multitask = True
            body_parts.append(part_dir.name)
            for cls in sub:
                severity_set.add(cls.name)
    if not multitask:
        # Single task - classes directly under root
        severity_set = set(d.name for d in parts)
    severity_classes = sorted(severity_set)
    body_parts = sorted(body_parts) if multitask else None
    if expect_multitask and not multitask:
        raise ValueError("Expected multi-task folder layout: root/<body_part>/<severity>/...")
    return DatasetSpec(severity_classes, body_parts, multitask)


def list_image_files(dataset_root: Path) -> List[Path]:
    files: List[Path] = []
    for path in dataset_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in ALLOWED_IMAGE_EXTS:
            files.append(path)
    return files


def _parse_labels_from_path(path: Path, spec: DatasetSpec) -> Tuple[str, Optional[str]]:
    # Expect .../<body_part>/<severity>/<file> or .../<severity>/<file>
    if spec.multitask:
        severity = path.parent.name
        body_part = path.parent.parent.name
        return severity, body_part
    else:
        severity = path.parent.name
        return severity, None


def build_tf_dataset(
    dataset_root: Path,
    image_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
    validation_split: float = 0.2,
    seed: int = 42,
    expect_multitask: bool = False,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, DatasetSpec]:
    spec = discover_dataset(dataset_root, expect_multitask)
    files = list_image_files(dataset_root)
    if not files:
        raise ValueError(f"No images found under {dataset_root}")

    # Build label indices
    severity_to_idx = {name: i for i, name in enumerate(spec.severity_classes)}
    body_part_to_idx = {name: i for i, name in enumerate(spec.body_part_classes or [])}

    records: List[Tuple[str, int, Optional[int]]] = []
    for f in files:
        sev_name, bp_name = _parse_labels_from_path(f, spec)
        sev_idx = severity_to_idx[sev_name]
        bp_idx = body_part_to_idx[bp_name] if (bp_name is not None) else None
        records.append((str(f), sev_idx, bp_idx))

    rng = np.random.default_rng(seed)
    rng.shuffle(records)
    split = int(len(records) * (1 - validation_split))
    train_recs = records[:split]
    val_recs = records[split:]

    def _load_and_preprocess(path_str: tf.Tensor) -> tf.Tensor:
        def _py_load(p: bytes) -> np.ndarray:
            arr = read_image_to_rgb(Path(p.decode("utf-8")), image_size)
            return preprocess_for_model(arr)

        x = tf.numpy_function(_py_load, [path_str], Tout=tf.float32)
        x.set_shape((*image_size, 3))
        return x

    def _augment(img: tf.Tensor) -> tf.Tensor:
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_flip_up_down(img)
        img = tf.image.random_brightness(img, max_delta=0.1)
        img = tf.image.random_contrast(img, lower=0.9, upper=1.1)
        img = tf.image.random_saturation(img, lower=0.9, upper=1.1)
        img = tf.clip_by_value(img, 0.0, 1.0)
        return img

    def _ds_from_records(recs: List[Tuple[str, int, Optional[int]]], training: bool) -> tf.data.Dataset:
        paths = [r[0] for r in recs]
        sev = [r[1] for r in recs]
        sev = tf.keras.utils.to_categorical(sev, num_classes=len(spec.severity_classes))
        if spec.multitask:
            bp = [r[2] for r in recs]
            assert None not in bp
            bp = tf.keras.utils.to_categorical(bp, num_classes=len(spec.body_part_classes or []))
            ds = tf.data.Dataset.from_tensor_slices((paths, {"severity": sev, "body_part": bp}))
        else:
            ds = tf.data.Dataset.from_tensor_slices((paths, sev))

        ds = ds.shuffle(len(paths), seed=seed) if training else ds
        ds = ds.map(lambda p, y: (_load_and_preprocess(p), y), num_parallel_calls=tf.data.AUTOTUNE)
        if training:
            ds = ds.map(lambda x, y: (_augment(x), y), num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
        return ds

    train_ds = _ds_from_records(train_recs, training=True)
    val_ds = _ds_from_records(val_recs, training=False)
    return train_ds, val_ds, spec


def save_metadata(out_dir: Path, spec: DatasetSpec) -> None:
    meta = {
        "severity_classes": spec.severity_classes,
        "body_part_classes": spec.body_part_classes,
        "multitask": spec.multitask,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))


def load_metadata(model_dir: Path) -> DatasetSpec:
    meta = json.loads((model_dir / "metadata.json").read_text())
    return DatasetSpec(
        severity_classes=meta["severity_classes"],
        body_part_classes=meta.get("body_part_classes"),
        multitask=meta.get("multitask", False),
    )


