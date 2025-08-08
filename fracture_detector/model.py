from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications import EfficientNetB0


@dataclass
class ModelConfig:
    image_size: Tuple[int, int] = (224, 224)
    base_trainable: bool = False
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    dropout_rate: float = 0.2


def build_backbone(input_shape: Tuple[int, int, int] = (224, 224, 3), trainable: bool = False) -> tf.keras.Model:
    base = EfficientNetB0(include_top=False, weights="imagenet", input_shape=input_shape)
    base.trainable = trainable
    inputs = layers.Input(shape=input_shape)
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    return models.Model(inputs, x, name="backbone_effnetb0")


def create_single_task_model(
    num_severity_classes: int,
    config: Optional[ModelConfig] = None,
) -> tf.keras.Model:
    if config is None:
        config = ModelConfig()
    backbone = build_backbone((*config.image_size, 3), config.base_trainable)
    inputs = backbone.input
    x = backbone.output
    if config.dropout_rate > 0:
        x = layers.Dropout(config.dropout_rate)(x)
    severity_logits = layers.Dense(num_severity_classes, activation="softmax", name="severity")(x)
    model = models.Model(inputs, severity_logits, name="fracture_single_task")
    return model


def create_multi_task_model(
    num_severity_classes: int,
    num_body_parts: int,
    config: Optional[ModelConfig] = None,
) -> tf.keras.Model:
    if config is None:
        config = ModelConfig()
    backbone = build_backbone((*config.image_size, 3), config.base_trainable)
    inputs = backbone.input
    x = backbone.output
    if config.dropout_rate > 0:
        x = layers.Dropout(config.dropout_rate)(x)
    severity_logits = layers.Dense(num_severity_classes, activation="softmax", name="severity")(x)
    body_part_logits = layers.Dense(num_body_parts, activation="softmax", name="body_part")(x)
    model = models.Model(inputs, {"severity": severity_logits, "body_part": body_part_logits}, name="fracture_multi_task")
    return model


def compile_model(model: tf.keras.Model, learning_rate: float = 1e-4) -> tf.keras.Model:
    # Determine if multi-output
    if isinstance(model.output, dict) or (isinstance(model.output, (list, tuple)) and len(model.output) == 2):
        loss = {"severity": "categorical_crossentropy", "body_part": "categorical_crossentropy"}
        metrics = {"severity": ["accuracy"], "body_part": ["accuracy"]}
    else:
        loss = "categorical_crossentropy"
        metrics = ["accuracy"]

    opt = optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=opt, loss=loss, metrics=metrics)
    return model


