"""Fracture Detector

Deep learning project for automated classification of bone fractures from medical images.

Modules:
- model: Network definitions (single-task and multi-task) and compile helpers
- utils: Data loading (incl. DICOM), preprocessing, augmentation, metrics
- train: Training pipeline with CLI
- predict: Single-image prediction with confidence scores
"""

from . import model, utils

__all__ = [
    "model",
    "utils",
]


