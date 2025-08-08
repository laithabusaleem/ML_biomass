"""Image Detector

A simple image classification project that uses color statistics (HSV mean) and
a Random Forest model to recognize classes in still images and a live webcam feed.

Modules:
- config: Paths and label configuration
- data: Dataset loading and feature extraction utilities
- model: Training, saving, and loading the classifier
- predict: Single-image prediction helpers
- webcam: Live webcam classification loop
- cli: Command-line interface entry points
"""

from . import config, data, model, predict, webcam

__all__ = [
    "config",
    "data",
    "model",
    "predict",
    "webcam",
]


