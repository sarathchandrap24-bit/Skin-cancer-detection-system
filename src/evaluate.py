"""
Evaluate the saved model on the test set and print the results in the terminal.

Nothing is retrained and no result files are overwritten; it only prints.

Run:  python src/evaluate.py      (or  .\run.bat test)
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import sys

import numpy as np
import pandas as pd

import config
from config import CLASS_NAMES, NUM_CLASSES
from utils import banner, make_dataset
from train import list_split_images, attach_lesion_ids, split_train_val, print_distribution


def main():
    import keras
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                                 confusion_matrix, f1_score, precision_score, recall_score,
                                 roc_auc_score)

    if not config.MODEL_PATH.exists():
        sys.exit(f"Model not found: {config.MODEL_PATH} (run .\\run.bat to train first)")

    # Load the saved best model
    banner("LOADING MODEL")
    model = keras.models.load_model(config.MODEL_PATH)
    print(f"Model: {config.MODEL_PATH}")

    # Count the images: the train folder is split into train/validation exactly as in
    # train.py (same seed), so these are the numbers the model was trained with
    train_all = attach_lesion_ids(list_split_images("train"), "train")
    test_df = attach_lesion_ids(list_split_images("test"), "test")
    train_df, val_df = split_train_val(train_all)
    print_distribution(train_df, val_df, test_df)

    # Test images: same preprocessing as training, no augmentation
    test_ds = make_dataset(test_df, config.BATCH_SIZE, training=False)

    # Predict: the predicted class is the one with the highest probability
    banner("PREDICTING TEST SET")
    probs = model.predict(test_ds, verbose=0)
    y_true = test_df["label"].values
    y_pred = probs.argmax(axis=1)

    # Per-class precision / recall / F1
    banner("PER-CLASS RESULTS")
    print(classification_report(y_true, y_pred, labels=np.arange(NUM_CLASSES),
                                target_names=CLASS_NAMES, digits=4, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=np.arange(NUM_CLASSES))
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_string())

    pct = lambda v: f"{100 * v:.2f}%"  # noqa: E731
    print(f"""
==================================================
HAM10000 EFFICIENTNETB0 RESULTS
==================================================
Total images       : {len(train_all) + len(test_df)}
Train images       : {len(train_df)}
Validation images  : {len(val_df)}
Test images        : {len(test_df)} (unseen during training)
--------------------------------------------------
Accuracy           : {pct(accuracy_score(y_true, y_pred))}
Balanced Accuracy  : {pct(balanced_accuracy_score(y_true, y_pred))}
Macro Precision    : {pct(precision_score(y_true, y_pred, average="macro", zero_division=0))}
Macro Recall       : {pct(recall_score(y_true, y_pred, average="macro", zero_division=0))}
Macro F1           : {pct(f1_score(y_true, y_pred, average="macro", zero_division=0))}
Weighted F1        : {pct(f1_score(y_true, y_pred, average="weighted", zero_division=0))}
Macro ROC-AUC (OvR): {roc_auc_score(y_true, probs, multi_class="ovr", average="macro"):.4f}
==================================================
Outputs describe a "Predicted class", not a clinical diagnosis.
""")


if __name__ == "__main__":
    main()
