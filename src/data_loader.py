"""Data loading, [0, 1] normalization, augmentation, and class weight utilities."""

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import tensorflow as tf

from src.config import BATCH_SIZE, CLASS_NAMES, CLASSIFICATION_DIR, IMG_SIZE, SEED
from src.data_exploration import _find_split_dir


def build_augmentation_layer() -> tf.keras.Sequential:
    """Create Keras data augmentation pipeline: flip, rotation, zoom, brightness, crop."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal", seed=SEED),
            tf.keras.layers.RandomRotation(0.15, seed=SEED),
            tf.keras.layers.RandomZoom(0.15, seed=SEED),
            tf.keras.layers.RandomBrightness(factor=0.15, value_range=(0.0, 1.0), seed=SEED),
            tf.keras.layers.RandomCrop(height=int(IMG_SIZE[0] * 0.9), width=int(IMG_SIZE[1] * 0.9), seed=SEED),
            tf.keras.layers.Resizing(IMG_SIZE[0], IMG_SIZE[1]),
        ],
        name="data_augmentation",
    )


def compute_class_weights(train_dir: Path) -> Dict[int, float]:
    """Compute balanced class weights from directory counts to mitigate class imbalance."""
    counts = []
    for cls_name in CLASS_NAMES:
        cls_dir = _find_split_dir(train_dir, (cls_name, cls_name.capitalize(), cls_name.upper()))
        n = len([p for p in cls_dir.iterdir() if p.is_file()]) if cls_dir.is_dir() else 0
        counts.append(max(n, 1))

    total = sum(counts)
    num_classes = len(counts)
    return {idx: total / (num_classes * count) for idx, count in enumerate(counts)}


def load_classification_datasets(
    dataset_dir: Path = CLASSIFICATION_DIR,
    img_size: Tuple[int, int] = IMG_SIZE,
    batch_size: int = BATCH_SIZE,
    augment_train: bool = True,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, Dict[int, float]]:
    """Load train, validation, and test datasets normalized to [0, 1]."""
    train_dir = _find_split_dir(dataset_dir, ("train", "TRAIN"))
    valid_dir = _find_split_dir(dataset_dir, ("valid", "val", "VALID", "VAL"))
    test_dir = _find_split_dir(dataset_dir, ("test", "TEST"))

    if not train_dir.is_dir():
        raise FileNotFoundError(
            f"Training directory not found at '{train_dir}'. "
            "Please place 'classification_dataset' in the project root."
        )

    common_kwargs = {
        "labels": "inferred",
        "label_mode": "binary",
        "class_names": CLASS_NAMES,
        "image_size": img_size,
        "batch_size": batch_size,
    }

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir, shuffle=True, seed=SEED, **common_kwargs
    )
    valid_ds = tf.keras.utils.image_dataset_from_directory(
        valid_dir, shuffle=False, **common_kwargs
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir, shuffle=False, **common_kwargs
    )

    # Normalize pixel values from [0, 255] to [0, 1]
    rescaler = tf.keras.layers.Rescaling(1.0 / 255.0)
    augmentation = build_augmentation_layer() if augment_train else None

    def preprocess_train(images: tf.Tensor, labels: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        images = rescaler(images)
        if augmentation is not None:
            images = augmentation(images, training=True)
        return tf.clip_by_value(images, 0.0, 1.0), labels

    def preprocess_eval(images: tf.Tensor, labels: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        return rescaler(images), labels

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.map(preprocess_train, num_parallel_calls=autotune).prefetch(autotune)
    valid_ds = valid_ds.map(preprocess_eval, num_parallel_calls=autotune).prefetch(autotune)
    test_ds = test_ds.map(preprocess_eval, num_parallel_calls=autotune).prefetch(autotune)

    class_weights = compute_class_weights(train_dir)
    return train_ds, valid_ds, test_ds, class_weights
