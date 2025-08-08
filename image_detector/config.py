from __future__ import annotations

from pathlib import Path
from typing import Dict


# Default labels matching the user's dataset layout
DEFAULT_CLASS_LABELS: Dict[str, int] = {
    "biomass": 0,
    "other_waste": 1,
    "nothing": 2,
}


ARTIFACTS_DIR = Path("artifacts")


def ensure_artifacts_dir() -> Path:
    """Create the artifacts directory if it does not exist and return its path."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    return ARTIFACTS_DIR


def infer_class_labels_from_subfolders(dataset_root: Path) -> Dict[str, int]:
    """Infer label mapping from immediate subfolders of the dataset root.

    Folders are sorted alphabetically and assigned incremental integer ids.
    """
    class_dirs = [p for p in dataset_root.iterdir() if p.is_dir()]
    class_names = sorted(p.name for p in class_dirs)
    return {name: idx for idx, name in enumerate(class_names)}


