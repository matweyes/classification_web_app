import os
import random

import keras
import tensorflow as tf
import numpy as np

DATASET_DIR = "dataset"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
TRAIN_RATIO = 0.7

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def _collect_files_per_class():
    """Return sorted class names and a dict mapping class name -> sorted file paths."""
    class_names = sorted(
        d for d in os.listdir(DATASET_DIR)
        if os.path.isdir(os.path.join(DATASET_DIR, d))
    )
    files_per_class = {}
    for cls in class_names:
        cls_dir = os.path.join(DATASET_DIR, cls)
        files = sorted(
            f for f in os.listdir(cls_dir)
            if os.path.splitext(f)[1].lower() in EXTENSIONS
        )
        files_per_class[cls] = [os.path.join(cls_dir, f) for f in files]
    return class_names, files_per_class


def _build_dataset(file_paths, labels):
    """Build a tf.data.Dataset of (image, one-hot label) from file paths and integer labels."""
    num_classes = max(labels) + 1

    ds = tf.data.Dataset.from_tensor_slices((file_paths, labels))

    def load_image(path, label):
        img = tf.io.read_file(path)
        img = tf.image.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, IMAGE_SIZE)
        label = tf.one_hot(label, num_classes)
        return img, label

    return ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)


def load_splits():
    """Stratified split: 70% train, ~15% val, ~15% test.

    Returns (train_ds, val_ds, test_ds, class_names), all batched.
    """
    class_names, files_per_class = _collect_files_per_class()
    rng = random.Random(SEED)

    train_paths, train_labels = [], []
    held_paths, held_labels = [], []

    for idx, cls in enumerate(class_names):
        paths = files_per_class[cls][:]
        rng.shuffle(paths)
        split = int(len(paths) * TRAIN_RATIO)
        train_paths.extend(paths[:split])
        train_labels.extend([idx] * split)
        held_paths.extend(paths[split:])
        held_labels.extend([idx] * (len(paths) - split))

    # shuffle train set
    train_combined = list(zip(train_paths, train_labels))
    rng.shuffle(train_combined)
    train_paths, train_labels = zip(*train_combined)

    # shuffle held-out, then split into val and test
    held_combined = list(zip(held_paths, held_labels))
    rng.shuffle(held_combined)
    held_mid = len(held_combined) // 2
    val_paths, val_labels = zip(*held_combined[:held_mid])
    test_paths, test_labels = zip(*held_combined[held_mid:])

    train_ds = _build_dataset(list(train_paths), list(train_labels)).shuffle(1000, seed=SEED).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    val_ds = _build_dataset(list(val_paths), list(val_labels)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    test_ds = _build_dataset(list(test_paths), list(test_labels)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    print(f"Classes ({len(class_names)}): {class_names}")
    print(f"Samples — train: {len(train_labels)}, val: {len(val_labels)}, test: {len(test_labels)}")

    return train_ds, val_ds, test_ds, class_names
