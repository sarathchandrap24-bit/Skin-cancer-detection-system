"""
Single-image prediction with HAM10000-EfficientNetB0-7Class.

Usage:
    python src/predict.py path/to/image.jpg [more images ...]

The output is a "Predicted class" from a research model, NOT a clinical diagnosis.
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import sys
import json

import numpy as np
from PIL import Image

import config
from config import CLASS_NAMES
from utils import crop_and_resize

_model = None


def load_model():
    global _model
    if _model is None:
        import keras

        if not config.MODEL_PATH.exists():
            sys.exit(f"Model not found: {config.MODEL_PATH} (run src/train.py first)")
        _model = keras.models.load_model(config.MODEL_PATH)
        if config.CLASS_NAMES_JSON.exists():
            with open(config.CLASS_NAMES_JSON) as fh:
                saved = json.load(fh)["class_names"]
            if saved != CLASS_NAMES:
                sys.exit(f"Class order mismatch: model {saved} vs code {CLASS_NAMES}")
    return _model


def preprocess_image(image_path):
    """Load -> RGB -> center crop -> 224x224 -> batch of 1 (same as training/testing)."""
    with Image.open(image_path) as img:
        rgb = np.asarray(img.convert("RGB"))
    image = crop_and_resize(rgb)
    # training/test images were cached as rounded uint8 before being fed to the model
    image = np.round(image.numpy()).astype(np.float32)
    return image[np.newaxis, ...]


def predict_image(image_path):
    """Return (predicted_class, confidence, {class: probability}) for one image."""
    model = load_model()
    probs = model.predict(preprocess_image(image_path), verbose=0)[0]
    idx = int(np.argmax(probs))
    all_probs = {cls: float(p) for cls, p in zip(CLASS_NAMES, probs)}
    return CLASS_NAMES[idx], float(probs[idx]), all_probs


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: python src/predict.py path/to/image.jpg [more images ...]")
    for path in sys.argv[1:]:
        predicted, confidence, all_probs = predict_image(path)
        print(f"\nImage: {path}")
        print(f"Predicted class: {predicted}")
        print(f"Confidence: {confidence * 100:.2f}%")
        print("\nAll probabilities:")
        for cls, p in all_probs.items():
            print(f"{cls}: {p * 100:.2f}%")
    print("\nNote: this is a model prediction for research use, not a medical diagnosis.")


if __name__ == "__main__":
    main()
