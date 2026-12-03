"""Shared helpers: environment, preprocessing, tf.data pipelines and plotting."""

import os
import random
import platform

import numpy as np

import config


def banner(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def set_seeds(seed=config.SEED):
    import tensorflow as tf
    import keras

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)


def report_environment():
    import tensorflow as tf
    import keras

    banner("ENVIRONMENT")
    print(f"Python version     : {platform.python_version()}")
    print(f"TensorFlow version : {tf.__version__}")
    print(f"Keras version      : {keras.__version__}")
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        print(f"GPU available      : YES ({len(gpus)})")
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError:
                pass
            details = tf.config.experimental.get_device_details(gpu)
            print(f"GPU name           : {details.get('device_name', gpu.name)}")
    else:
        print("GPU available      : NO -> training on CPU")
        if platform.system() == "Windows":
            print("  (TensorFlow >= 2.11 has no native Windows GPU support; use WSL2 "
                  "or TF 2.10 + Python 3.10 + CUDA 11.2 for GPU.)")
    return bool(gpus)


# ---------------------------------------------------------------------------
# Preprocessing (identical for training, testing, predict.py and Grad-CAM)
# ---------------------------------------------------------------------------
def crop_and_resize(image):
    """Center-crop a HxWx3 image to a square, then resize to IMAGE_SIZE.

    Returns float32 pixels in [0, 255]. EfficientNetB0 in Keras contains its own
    Rescaling + Normalization layers, so no extra normalization is applied here.
    """
    import tensorflow as tf

    image = tf.convert_to_tensor(image)
    shape = tf.shape(image)
    h, w = shape[0], shape[1]
    side = tf.minimum(h, w)
    top = (h - side) // 2
    left = (w - side) // 2
    image = tf.image.crop_to_bounding_box(image, top, left, side, side)
    image = tf.image.resize(tf.cast(image, tf.float32), config.IMAGE_SIZE,
                            method="bilinear", antialias=True)
    return tf.clip_by_value(image, 0.0, 255.0)


def load_image_file(path):
    import tensorflow as tf

    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img = crop_and_resize(img)
    return tf.cast(tf.round(img), tf.uint8)  # cache compactly as uint8


def build_augmenter():
    import keras
    from keras import layers

    seed = config.SEED
    return keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical", seed=seed),
        layers.RandomRotation(0.10, fill_mode="reflect", seed=seed + 1),
        layers.RandomZoom(0.10, fill_mode="reflect", seed=seed + 2),
        layers.RandomContrast(0.10, seed=seed + 3),
    ], name="train_augmentation")


def make_dataset(df, batch_size, training, augmenter=None):
    import tensorflow as tf

    AUTOTUNE = tf.data.AUTOTUNE
    paths = df["path"].values
    labels = tf.one_hot(df["label"].values, config.NUM_CLASSES)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(lambda p, y: (load_image_file(p), y), num_parallel_calls=AUTOTUNE)
    ds = ds.cache()  # decoded + resized images kept in RAM (uint8)
    if training:
        ds = ds.shuffle(len(df), seed=config.SEED, reshuffle_each_iteration=True)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=AUTOTUNE)
    ds = ds.batch(batch_size)
    if training and augmenter is not None:
        ds = ds.map(lambda x, y: (augmenter(x, training=True), y), num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


# ---------------------------------------------------------------------------
# Model statistics
# ---------------------------------------------------------------------------
def count_params(model):
    import keras

    trainable = int(sum(keras.ops.size(w) for w in model.trainable_weights))
    non_trainable = int(sum(keras.ops.size(w) for w in model.non_trainable_weights))
    return trainable + non_trainable, trainable, non_trainable


def print_params(model, title):
    total, trainable, non_trainable = count_params(model)
    print(f"{title}: total={total:,}  trainable={trainable:,}  non-trainable={non_trainable:,}")


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def save_training_curves(history_df, stage1_epochs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ep = history_df["epoch"]
    for ax, metric, title in [(axes[0], "accuracy", "Training vs validation accuracy"),
                              (axes[1], "loss", "Training vs validation loss")]:
        ax.plot(ep, history_df[metric], "o-", label=f"train {metric}")
        ax.plot(ep, history_df[f"val_{metric}"], "s-", label=f"validation {metric}")
        if metric == "accuracy" and "val_macro_f1" in history_df:
            ax.plot(ep, history_df["val_macro_f1"], "^--", label="validation macro F1")
        ax.axvline(stage1_epochs + 0.5, color="gray", linestyle=":", label="start of fine-tuning")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(config.MODEL_NAME)
    fig.tight_layout()
    out = config.FIGURES_DIR / "training_curves.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved: {out}")


def save_confusion_matrix(cm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    for normalized in (False, True):
        data = cm.astype(float) / cm.sum(axis=1, keepdims=True) if normalized else cm
        fig, ax = plt.subplots(figsize=(8, 7))
        sns.heatmap(data, annot=True, fmt=".2f" if normalized else "d", cmap="Blues",
                    xticklabels=config.CLASS_NAMES, yticklabels=config.CLASS_NAMES,
                    cbar=True, square=True, ax=ax)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")
        ax.set_title("Confusion matrix (row-normalized = per-class recall)" if normalized
                     else "Confusion matrix (test set, counts)")
        fig.tight_layout()
        name = "confusion_matrix_normalized.png" if normalized else "confusion_matrix.png"
        out = config.FIGURES_DIR / name
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"Saved: {out}")
