"""
HAM10000-EfficientNetB0-7Class : complete training + testing pipeline
=====================================================================

Input 224x224x3 -> EfficientNetB0 (ImageNet) -> GlobalAveragePooling -> BatchNorm
-> Dropout(0.30) -> Dense(7, softmax)

Pipeline
  1. Environment report (TF / Python / GPU)
  2. Image validation (corrupt / unreadable / non-RGB-convertible files)
  3. Data-leakage checks (identical images, lesion_id overlap)
  4. Lesion-level stratified 90/10 train/validation split of the TRAIN folder
  5. Class weights (sqrt of sklearn "balanced", training portion only)
  6. Stage 1: frozen backbone, train head (Adam 1e-3)
  7. Stage 2: fine-tune block5a..top (BatchNorm kept frozen, Adam 1e-4)
  8. Final test evaluation on the untouched TEST folder
  9. Reports: curves, confusion matrix, classification report, predictions

The model output is a "Predicted class", not a clinical diagnosis.

Run:  python src/train.py
"""

import os

# Hide TensorFlow's long startup messages so the output is easier to read.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import sys        # to stop the program with an error message
import json       # to save settings/results as .json files
import time       # to measure how long training takes
import hashlib    # to make a "fingerprint" (MD5) of every image file

import numpy as np    # number arrays
import pandas as pd   # tables (like Excel sheets in Python)

# Our own files: all settings live in config.py, shared helpers in utils.py
import config
from config import CLASS_NAMES, NUM_CLASSES
from utils import (banner, set_seeds, report_environment, build_augmenter, make_dataset,
                   print_params, save_training_curves, save_confusion_matrix)


def list_split_images(split):
    """Return DataFrame(image_id, path, label_name, label) for DATASET_DIR/<split>/<class>/."""
    # Make a table of every image in the "train" or "test" folder.
    # The folder name tells us the class, e.g. .../train/mel/ISIC_0024310.jpg -> "mel".
    rows = []
    split_dir = os.path.join(config.DATASET_DIR, split)
    if not os.path.isdir(split_dir):
        sys.exit(f"ERROR: folder not found: {split_dir}")

    # Go through the 7 class folders in the fixed order: nv=0, mel=1, ..., df=6
    for label, cls in enumerate(CLASS_NAMES):
        cls_dir = os.path.join(split_dir, cls)
        if not os.path.isdir(cls_dir):
            sys.exit(f"ERROR: class folder not found: {cls_dir}")
        for fname in sorted(os.listdir(cls_dir)):
            if fname.lower().endswith(config.IMAGE_EXTENSIONS):
                # One row per image: its id, where it is, class name, class number
                rows.append({
                    "image_id": os.path.splitext(fname)[0],
                    "path": os.path.join(cls_dir, fname),
                    "label_name": cls,
                    "label": label,
                })

    # Warn (don't silently skip) if there are folders that are not one of the 7 classes
    extra = sorted(set(os.listdir(split_dir)) - set(CLASS_NAMES))
    extra = [e for e in extra if os.path.isdir(os.path.join(split_dir, e))]
    if extra:
        print(f"WARNING: unexpected folders in {split_dir} ignored: {extra}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1. Image validation
# ---------------------------------------------------------------------------
def validate_images(df_all):
    # Open EVERY image once before training to make sure none are broken.
    from PIL import Image

    banner("IMAGE VALIDATION (train + test)")
    records = []
    for row in df_all.itertuples(index=False):
        status, detail, width, height, mode, md5 = "OK", "", None, None, None, None
        try:
            # Read the raw file and make its MD5 fingerprint.
            # Two files with the same fingerprint are exactly identical.
            with open(row.path, "rb") as fh:
                data = fh.read()
            md5 = hashlib.md5(data).hexdigest()

            # Check the file structure is a valid image
            with Image.open(row.path) as img:
                img.verify()  # structural check

            # Fully decode the image and convert it to RGB (3 colour channels)
            with Image.open(row.path) as img:
                fmt = img.format
                mode = img.mode
                width, height = img.size
                img.convert("RGB").load()  # full decode + RGB conversion

            # Only JPEG/PNG are allowed, and the image must not be tiny
            if fmt not in ("JPEG", "PNG"):
                status, detail = "INVALID_FORMAT", f"format={fmt}"
            elif width < 32 or height < 32:
                status, detail = "TOO_SMALL", f"{width}x{height}"
        except Exception as exc:  # noqa: BLE001 - every failure must be reported
            # The file could not be opened -> corrupted or unreadable
            status, detail = "CORRUPT_OR_UNREADABLE", f"{type(exc).__name__}: {exc}"

        # Save one result row per image
        records.append({
            "split": row.split, "class": row.label_name, "image_id": row.image_id,
            "path": row.path, "status": status, "detail": detail,
            "width": width, "height": height, "mode": mode, "md5": md5,
        })

    # Save the full report as a CSV file
    report = pd.DataFrame(records)
    out = config.LOGS_DIR / "image_validation_report.csv"
    report.to_csv(out, index=False)

    # If ANY image is broken, print it and STOP (never ignore bad files silently)
    bad = report[report["status"] != "OK"]
    print(f"Checked {len(report)} images -> {len(report) - len(bad)} OK, {len(bad)} problematic")
    print(f"Image sizes found: {report.groupby(['width', 'height']).size().to_dict()}")
    if len(bad):
        print("PROBLEMATIC FILES:")
        for r in bad.itertuples(index=False):
            print(f"  [{r.status}] {r.path}  {r.detail}")
        sys.exit("Stopping: fix or remove the problematic files listed above "
                 f"(see {out}). They were NOT silently ignored.")
    print(f"Report saved: {out}")
    return report


# ---------------------------------------------------------------------------
# 2. Leakage checks
# ---------------------------------------------------------------------------
def leakage_checks(train_df, test_df, validation_report):
    # "Leakage" = test images (or copies of them) sneaking into training.
    # That would make the test score look better than it really is.
    banner("DATA LEAKAGE CHECKS")
    lines = []

    # Small helper: print PASS/FAIL for one check and remember the line
    def check(name, passed, info=""):
        msg = f"[{'PASS' if passed else 'FAIL'}] {name}" + (f"  ({info})" if info else "")
        print(msg)
        lines.append(msg)
        return passed

    ok = True

    # Check 1: the same image name must not be in both train and test
    shared_ids = set(train_df.image_id) & set(test_df.image_id)
    ok &= check("No image_id in both train and test", not shared_ids, f"{len(shared_ids)} shared")

    # Check 2: no identical file in both (compare MD5 fingerprints), even if renamed
    md5 = validation_report.set_index("path")["md5"]
    train_hash = set(md5[train_df.path])
    test_hash = set(md5[test_df.path])
    dup = train_hash & test_hash
    ok &= check("No byte-identical image in both train and test", not dup, f"{len(dup)} identical")

    # Check 3: the same LESION must not be in both train and test.
    # (One lesion can have several photos - they must stay on the same side.)
    if train_df["lesion_id"].notna().all() and test_df["lesion_id"].notna().all():
        shared_lesions = set(train_df.lesion_id) & set(test_df.lesion_id)
        ok &= check("Train/test split is lesion-level (no lesion_id overlap)",
                    not shared_lesions, f"{len(shared_lesions)} shared lesions")
    else:
        check("lesion_id available for every image", False, "lesion_id not available")

    # These rules are guaranteed by how this program is written
    for msg in [
        "Test images are never passed to the augmentation pipeline (train only)",
        "Validation set is carved out of the TRAIN folder only (lesion-level)",
        "Class weights are computed from the training portion only",
        "EarlyStopping / ReduceLROnPlateau / checkpoint selection use validation only",
        "Test set is evaluated once, after all training has finished",
    ]:
        check(msg, True, "enforced by pipeline design")

    # Save the results, and STOP if any real check failed
    with open(config.LOGS_DIR / "leakage_checks.txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    if not ok:
        sys.exit("Stopping: leakage check failed. The split was NOT modified.")


def attach_lesion_ids(df, split):
    # Add the lesion_id of every image, read from train.csv / test.csv.
    # We need it to keep all photos of one lesion together.
    csv_path = config.DATASET_DIR / f"{split}.csv"
    if csv_path.exists():
        meta = pd.read_csv(csv_path)[["image_id", "lesion_id", "dx"]]
        df = df.merge(meta, on="image_id", how="left")   # join the two tables on image_id

        # Safety check: the folder an image is in must match its label (dx) in the CSV
        mismatched = df[df["dx"].notna() & (df["dx"] != df["label_name"])]
        if len(mismatched):
            sys.exit(f"ERROR: {len(mismatched)} images in {split}/ are in a folder that "
                     f"does not match their dx in {csv_path}")
        missing = df["lesion_id"].isna().sum()
        if missing:
            print(f"WARNING: {missing} {split} images have no lesion_id in {csv_path}")
        df = df.drop(columns=["dx"])
    else:
        print(f"WARNING: {csv_path} not found -> lesion_id unavailable")
        df["lesion_id"] = np.nan
    return df


# ---------------------------------------------------------------------------
# 3. Lesion-level train / validation split
# ---------------------------------------------------------------------------
def split_train_val(train_all):
    # Split the TRAIN folder into 90% training + 10% validation.
    # Validation is used during training to check progress; the TEST folder is not touched.
    from sklearn.model_selection import StratifiedGroupKFold

    banner("TRAIN / VALIDATION SPLIT (lesion-level, from the TRAIN folder only)")

    # If the split was saved before, reuse it exactly. This keeps train/validation
    # identical across runs and scikit-learn versions (different versions can
    # shuffle differently even with the same seed).
    split_csv = config.TRAIN_VAL_SPLIT_CSV
    if split_csv.exists():
        saved = pd.read_csv(split_csv).set_index("image_id")["subset"]
        if set(saved.index) == set(train_all["image_id"]):
            print(f"Using saved split: {split_csv}")
            subset = train_all["image_id"].map(saved)
            tr = train_all[subset == "train"].reset_index(drop=True)
            va = train_all[subset == "validation"].reset_index(drop=True)
            assert not (set(tr.lesion_id) & set(va.lesion_id)), "lesion overlap train/val"
            return tr, va
        print(f"WARNING: {split_csv} does not match the train folder -> making a new split")

    # "groups" = lesion_id, so all photos of one lesion go to the same side
    groups = train_all["lesion_id"].fillna(train_all["image_id"])

    # 1 / 0.10 = 10 parts; we take 1 part (10%) as validation.
    # "Stratified" = every class keeps the same proportion in both parts.
    n_splits = int(round(1 / config.VAL_FRACTION))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=config.SEED)
    tr_idx, va_idx = next(sgkf.split(train_all, train_all["label"], groups))
    tr = train_all.iloc[tr_idx].reset_index(drop=True)
    va = train_all.iloc[va_idx].reset_index(drop=True)

    # Double-check: no lesion is in both training and validation
    assert not (set(groups.iloc[tr_idx]) & set(groups.iloc[va_idx])), "lesion overlap train/val"

    # Save the split so later runs (and evaluate.py / analysis.py) use the same one
    pd.concat([tr.assign(subset="train"), va.assign(subset="validation")])[
        ["image_id", "lesion_id", "label_name", "subset"]].to_csv(split_csv, index=False)
    print(f"Split saved: {split_csv}")
    return tr, va


def print_distribution(train_df, val_df, test_df):
    # Print how many images of each class are in train / validation / test
    total = len(train_df) + len(val_df) + len(test_df)
    print(f"{'Class':<7}{'Train':>8}{'Val':>7}{'Test':>7}")
    for i, cls in enumerate(CLASS_NAMES):
        print(f"{cls:<7}{(train_df.label == i).sum():>8}{(val_df.label == i).sum():>7}"
              f"{(test_df.label == i).sum():>7}")
    print(f"{'TOTAL':<7}{len(train_df):>8}{len(val_df):>7}{len(test_df):>7}")
    print(f"Share of dataset: train {len(train_df) / total:.1%} | "
          f"val {len(val_df) / total:.1%} | test {len(test_df) / total:.1%}")


# ---------------------------------------------------------------------------
# 4. Model
# ---------------------------------------------------------------------------
def build_model():
    import keras
    from keras import layers
    from keras.applications import EfficientNetB0

    # Input: one colour image of 224 x 224 pixels with 3 channels (R, G, B)
    inputs = keras.Input(shape=config.IMAGE_SIZE + (3,), name="input_image")

    # BACKBONE: EfficientNetB0, already trained on ImageNet (1.2 million photos).
    #   weights="imagenet" -> reuse what it already learned (edges, colours, textures)
    #   include_top=False  -> remove its original 1000-class output layer
    # input_tensor= keeps every backbone layer directly inside this model (not nested),
    # so model.get_layer("top_activation") is reachable for Grad-CAM.
    backbone = EfficientNetB0(include_top=False, weights="imagenet", input_tensor=inputs)
    features = backbone.output  # 7 x 7 x 1280 (layer "top_activation")

    # OUR NEW HEAD (the part that decides the 7 classes):
    # Average each of the 1280 feature maps (7x7) into one number -> 1280 numbers
    x = layers.GlobalAveragePooling2D(name="global_average_pooling")(features)
    # Keep those 1280 numbers on a stable scale, which makes training smoother
    x = layers.BatchNormalization(name="classifier_batch_norm")(x)
    # During training, randomly switch off 30% of them, so the model can't memorise
    x = layers.Dropout(rate=0.30, name="classifier_dropout")(x)
    # Final layer: 7 outputs, one per class. Softmax turns them into
    # probabilities that add up to 1 (100%).
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", dtype="float32",
                           name="classification_output")(x)

    model = keras.Model(inputs, outputs, name=config.MODEL_NAME.replace("-", "_"))

    # Remember which layers belong to EfficientNetB0 (so we can freeze/unfreeze them later)
    backbone_layer_names = {l.name for l in backbone.layers}
    return model, backbone_layer_names


def backbone_layers(model, backbone_names):
    # Return only the EfficientNetB0 layers (not our new head)
    return [l for l in model.layers if l.name in backbone_names]


def configure_stage1(model, backbone_names):
    # STAGE 1: freeze the whole backbone -> its weights do NOT change.
    # Only the new head (about 11.5K numbers) learns.
    for layer in backbone_layers(model, backbone_names):
        layer.trainable = False


def configure_stage2(model, backbone_names):
    # STAGE 2 (fine-tuning): unfreeze the TOP part of EfficientNetB0,
    # from block5a to the end, so it can adapt to skin images.
    # Earlier blocks (basic edges/colours) stay frozen.
    from keras import layers

    unfreeze = False
    for layer in backbone_layers(model, backbone_names):
        if layer.name.startswith(config.STAGE2_FIRST_TRAINABLE_BLOCK):
            unfreeze = True   # from block5a onwards, layers become trainable
        if isinstance(layer, layers.BatchNormalization):
            # BatchNorm layers stay frozen: re-learning their statistics on
            # a small dataset would damage the pretrained features
            layer.trainable = False  # keep BN statistics frozen
        else:
            layer.trainable = unfreeze


def compile_model(model, lr):
    # Tell the model HOW to learn:
    #   optimizer = Adam with learning rate "lr" (how big each learning step is)
    #   loss      = categorical cross-entropy (the error for multi-class softmax)
    #   metrics   = numbers printed during training so we can watch progress
    import keras

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss=keras.losses.CategoricalCrossentropy(),
        metrics=["accuracy",
                 keras.metrics.Precision(name="precision"),
                 keras.metrics.Recall(name="recall")],
    )


# ---------------------------------------------------------------------------
# 5. Batch size probe (GPU only)
# ---------------------------------------------------------------------------
def choose_batch_size(model, backbone_names, has_gpu):
    # Batch size = how many images the model looks at before one learning step.
    # Use 32; on a GPU, switch to 16 (with a warning) if 32 does not fit in memory.
    import tensorflow as tf

    banner("BATCH SIZE")
    if not has_gpu:
        # On the CPU memory is not a problem -> just use 32
        print(f"CPU training -> batch size {config.BATCH_SIZE}")
        return config.BATCH_SIZE

    # Probe the most memory-hungry configuration (stage 2) without changing any weights.
    configure_stage2(model, backbone_names)
    try:
        # Try one fake batch of 32 random images (gradients computed, but not applied)
        x = tf.random.uniform((config.BATCH_SIZE,) + config.IMAGE_SIZE + (3,), 0, 255)
        y = tf.one_hot(tf.zeros(config.BATCH_SIZE, tf.int32), NUM_CLASSES)
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.keras.losses.categorical_crossentropy(
                y, model(x, training=True)))
        tape.gradient(loss, model.trainable_variables)
        chosen = config.BATCH_SIZE
        print(f"Batch size {config.BATCH_SIZE} fits in GPU memory.")
    except tf.errors.ResourceExhaustedError:
        # Out of GPU memory -> fall back to 16, and say so clearly
        chosen = config.FALLBACK_BATCH_SIZE
        print(f"WARNING: batch size {config.BATCH_SIZE} ran out of GPU memory -> "
              f"switching to batch size {config.FALLBACK_BATCH_SIZE}.")
    finally:
        configure_stage1(model, backbone_names)   # go back to the Stage 1 setup
    print(f"Final batch size: {chosen}")
    return chosen


# ---------------------------------------------------------------------------
# 6. Callbacks
# ---------------------------------------------------------------------------
# A "callback" is a small helper that Keras runs automatically after every epoch
# (one epoch = the model has seen every training image once).
def make_macro_f1_callback(val_ds, y_val, best_path, state):
    import keras
    from sklearn.metrics import f1_score, recall_score

    class ValMacroF1(keras.callbacks.Callback):
        """Computes validation macro-F1 each epoch and saves the best model by it."""

        def __init__(self, stage):
            super().__init__()
            self.stage = stage   # 1 or 2, only used for printing

        def on_epoch_end(self, epoch, logs=None):
            logs = logs if logs is not None else {}

            # Predict every validation image; the predicted class is the one
            # with the highest probability (argmax)
            probs = self.model.predict(val_ds, verbose=0)
            y_pred = probs.argmax(axis=1)

            # Macro F1 = average F1 of the 7 classes, every class counts equally
            # (so rare classes like df matter as much as nv)
            f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)
            # Balanced accuracy = average recall of the 7 classes
            bal = recall_score(y_val, y_pred, average="macro", zero_division=0)
            logs["val_macro_f1"] = f1
            logs["val_balanced_acc"] = bal
            lr = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))
            logs["lr"] = lr

            # If this is the best macro F1 so far, SAVE the model.
            # This saved file becomes our final model.
            improved = f1 > state["best_f1"]
            if improved:
                state["best_f1"] = f1
                state["best_where"] = f"stage {self.stage}, epoch {epoch + 1}"
                self.model.save(best_path)

            # Print one progress line for this epoch
            print(f"  [Stage {self.stage}] Epoch {epoch + 1:02d} | "
                  f"loss {logs.get('loss', float('nan')):.4f} acc {logs.get('accuracy', float('nan')):.4f} | "
                  f"val_loss {logs.get('val_loss', float('nan')):.4f} val_acc {logs.get('val_accuracy', float('nan')):.4f} | "
                  f"val_macroF1 {f1:.4f} val_balAcc {bal:.4f} | lr {lr:.1e}"
                  + ("  <- best model saved" if improved else ""))

    return ValMacroF1


def stage_callbacks(stage, patience, f1_cb_cls, use_reduce_lr):
    import keras

    cbs = [
        # 1) Our macro-F1 helper above (prints progress + saves the best model)
        f1_cb_cls(stage),
        # 2) ModelCheckpoint: also save the model with the lowest validation loss (backup)
        keras.callbacks.ModelCheckpoint(
            str(config.MODELS_DIR / f"stage{stage}_best_val_loss.keras"),
            monitor="val_loss", save_best_only=True, verbose=0),
        # 3) EarlyStopping: stop training if validation loss has not improved
        #    for "patience" epochs in a row (3 in stage 1, 5 in stage 2)
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                      restore_best_weights=True, verbose=1),
    ]
    if use_reduce_lr:
        # 4) ReduceLROnPlateau: if validation loss does not improve for 2 epochs,
        #    make the learning rate 5x smaller (x 0.2), but never below 1e-7
        cbs.append(keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.2,
                                                     patience=2, min_lr=1e-7, verbose=1))
    return cbs


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
# Everything below runs in order when you type:  python src/train.py
def main():
    t_start = time.time()   # start the timer

    # Create the output folders if they don't exist yet
    for d in (config.MODELS_DIR, config.FIGURES_DIR, config.METRICS_DIR, config.LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # Print Python / TensorFlow versions and whether a GPU is available
    has_gpu = report_environment()
    import keras
    from sklearn.utils.class_weight import compute_class_weight
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                                 confusion_matrix, f1_score, precision_score, recall_score,
                                 roc_auc_score)
    # Fix all random numbers to seed 42 so the run can be repeated
    set_seeds(config.SEED)

    # ---- Data discovery -------------------------------------------------
    # STEP 1: find all images and add their lesion_id
    banner("DATASET")
    print(f"Dataset directory: {config.DATASET_DIR}")
    train_all = attach_lesion_ids(list_split_images("train"), "train")
    test_df = attach_lesion_ids(list_split_images("test"), "test")
    print(f"Train folder: {len(train_all)} images | Test folder: {len(test_df)} images")

    # STEP 2: check every image is readable, and check for leakage
    all_df = pd.concat([train_all.assign(split="train"), test_df.assign(split="test")],
                       ignore_index=True)
    validation_report = validate_images(all_df)
    leakage_checks(train_all, test_df, validation_report)

    # STEP 3: split the train folder into training (90%) and validation (10%)
    train_df, val_df = split_train_val(train_all)
    print_distribution(train_df, val_df, test_df)
    # Save which image went where (for the record)
    pd.concat([train_df.assign(subset="train"), val_df.assign(subset="validation"),
               test_df.assign(subset="test")])[["subset", "image_id", "lesion_id", "label_name", "path"]] \
        .to_csv(config.LOGS_DIR / "data_split_used.csv", index=False)

    # ---- Class weights --------------------------------------------------
    # STEP 4: class weights. The data is imbalanced (67% nv, about 1% df).
    # Rare classes get a bigger weight, so a mistake on them counts more.
    # "balanced" weight = total images / (7 x images of that class).
    # We take the square root to make the weights gentler (0.46 ... 3.61).
    # Computed from the TRAINING part only (never from test).
    banner("CLASS WEIGHTS (training portion only)")
    balanced = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES),
                                    y=train_df["label"].values)
    softened = np.sqrt(balanced)
    class_weight = {i: float(w) for i, w in enumerate(softened)}
    print(f"{'Class':<7}{'n_train':>9}{'balanced':>10}{'used (sqrt)':>13}")
    for i, cls in enumerate(CLASS_NAMES):
        print(f"{cls:<7}{(train_df.label == i).sum():>9}{balanced[i]:>10.3f}{softened[i]:>13.3f}")

    # ---- Model ----------------------------------------------------------
    # STEP 5: build the model and print its summary (layers + parameter counts)
    banner("MODEL")
    model, backbone_names = build_model()
    configure_stage1(model, backbone_names)
    model.summary(line_length=120, expand_nested=False, show_trainable=True)
    print(f"Number of layers in model: {len(model.layers)}")
    print(f"Grad-CAM target layer    : '{config.GRADCAM_LAYER}' output shape "
          f"{model.get_layer(config.GRADCAM_LAYER).output.shape}")
    print_params(model, "Stage 1 parameters")

    batch_size = choose_batch_size(model, backbone_names, has_gpu)

    # STEP 6: build the data pipelines that feed images to the model.
    # Only the TRAINING data gets augmentation (random flips/rotation/zoom/contrast).
    # Validation images are used as they are.
    augmenter = build_augmenter()
    train_ds = make_dataset(train_df, batch_size, training=True, augmenter=augmenter)
    val_ds = make_dataset(val_df, batch_size, training=False)
    y_val = val_df["label"].values

    # Where the best model is saved, and the best macro F1 seen so far
    best_path = str(config.MODEL_PATH)
    state = {"best_f1": -1.0, "best_where": None}
    f1_cb = make_macro_f1_callback(val_ds, y_val, best_path, state)

    # ---- Stage 1 --------------------------------------------------------
    # STEP 7 - STAGE 1 TRAINING: backbone frozen, only the new head learns.
    # Learning rate 1e-3 (0.001), up to 10 epochs.
    banner("STAGE 1 - TRANSFER LEARNING (backbone frozen)")
    configure_stage1(model, backbone_names)
    compile_model(model, config.STAGE1_LR)
    print_params(model, "Stage 1 parameters")
    # model.fit = the actual training loop
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=config.STAGE1_EPOCHS,
                   class_weight=class_weight, verbose=2,
                   callbacks=stage_callbacks(1, config.STAGE1_PATIENCE, f1_cb, use_reduce_lr=True))
    hist1 = pd.DataFrame(h1.history)   # loss/accuracy of every epoch
    hist1.insert(0, "stage", 1)

    # ---- Stage 2 --------------------------------------------------------
    # STEP 8 - STAGE 2 FINE-TUNING: unfreeze block5a..top (BatchNorm stays frozen).
    # Learning rate 1e-4 (10x smaller) so the pretrained features change only gently.
    # Up to 30 epochs.
    banner("STAGE 2 - FINE-TUNING (block5a..top unfrozen, BatchNorm frozen)")
    # continue from the best stage-1 weights (by validation macro F1)
    model.load_weights(best_path)
    configure_stage2(model, backbone_names)
    compile_model(model, config.STAGE2_LR)
    trainable_layers = [l.name for l in model.layers if l.trainable and l.weights]
    print(f"Trainable layers with weights: {len(trainable_layers)} "
          f"(first: {trainable_layers[0]}, last: {trainable_layers[-1]})")
    print_params(model, "Stage 2 parameters")
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=config.STAGE2_EPOCHS,
                   class_weight=class_weight, verbose=2,
                   callbacks=stage_callbacks(2, config.STAGE2_PATIENCE, f1_cb, use_reduce_lr=True))
    hist2 = pd.DataFrame(h2.history)
    hist2.insert(0, "stage", 2)

    # Join both stages into one history table, save it, and draw the training curves
    history = pd.concat([hist1, hist2], ignore_index=True)
    history.insert(0, "epoch", np.arange(1, len(history) + 1))
    history.to_csv(config.METRICS_DIR / "training_history.csv", index=False)
    print(f"\nBest validation macro F1 {state['best_f1']:.4f} at {state['best_where']}")
    save_training_curves(history, len(hist1))

    # ---- Save metadata --------------------------------------------------
    # Save the class order, image size, preprocessing and Grad-CAM layer name,
    # so predict.py and the Grad-CAM step use exactly the same settings
    meta = {
        "model_name": config.MODEL_NAME,
        "model_file": f"models/{config.MODEL_FILE}",
        "class_names": CLASS_NAMES,
        "class_indices": {c: i for i, c in enumerate(CLASS_NAMES)},
        "class_descriptions": config.CLASS_DESCRIPTIONS,
        "image_size": list(config.IMAGE_SIZE),
        "preprocessing": "RGB -> center square crop -> resize 224x224 (bilinear, antialias) "
                         "-> float32 in [0,255]; EfficientNetB0 normalizes internally",
        "gradcam_layer": config.GRADCAM_LAYER,
        "best_checkpoint": state["best_where"],
        "best_val_macro_f1": state["best_f1"],
    }
    with open(config.CLASS_NAMES_JSON, "w") as fh:
        json.dump(meta, fh, indent=2)

    # ---- Final test (first and only use of the test set) ---------------
    # STEP 9 - TESTING: training is finished. Now, for the FIRST and ONLY time,
    # we use the 1,995 test images the model has never seen.
    banner("FINAL TEST EVALUATION (test set used for the first time)")
    best_model = keras.models.load_model(best_path)   # load the best saved model
    compile_model(best_model, config.STAGE2_LR)
    test_ds = make_dataset(test_df, batch_size, training=False)   # NO augmentation
    eval_res = best_model.evaluate(test_ds, verbose=0, return_dict=True)   # test loss
    probs = best_model.predict(test_ds, verbose=0)   # 7 probabilities per test image
    y_true = test_df["label"].values                 # the correct answers
    y_pred = probs.argmax(axis=1)                    # predicted class = highest probability

    # Compare predictions with the correct answers:
    #   accuracy          = % of images predicted correctly
    #   balanced accuracy = average recall of the 7 classes
    #   precision         = of the images predicted as class X, how many really are X
    #   recall            = of the real class X images, how many we found
    #   F1                = balance of precision and recall
    #   macro    = every class counts equally (fair to rare classes)
    #   weighted = classes count by their number of images
    #   ROC-AUC  = how well the probabilities rank each class (1.0 = perfect)
    metrics = {
        "test_loss": float(eval_res["loss"]),
        "test_accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "weighted_recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "macro_roc_auc_ovr": roc_auc_score(y_true, probs, multi_class="ovr", average="macro"),
    }
    # ROC-AUC for each class separately (that class vs all the others)
    per_class_auc = {cls: roc_auc_score((y_true == i).astype(int), probs[:, i])
                     for i, cls in enumerate(CLASS_NAMES)}
    metrics["per_class_roc_auc"] = per_class_auc
    metrics = {k: (float(v) if not isinstance(v, dict) else {a: float(b) for a, b in v.items()})
               for k, v in metrics.items()}
    with open(config.METRICS_DIR / "test_metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)

    # Classification report: precision / recall / F1 / support for each of the 7 classes
    report_dict = classification_report(y_true, y_pred, labels=np.arange(NUM_CLASSES),
                                        target_names=CLASS_NAMES, output_dict=True,
                                        zero_division=0)
    report_df = pd.DataFrame(report_dict).T
    report_df.index.name = "class"
    report_df.loc[CLASS_NAMES, "roc_auc"] = [per_class_auc[c] for c in CLASS_NAMES]
    report_df.to_csv(config.METRICS_DIR / "classification_report.csv")
    print(classification_report(y_true, y_pred, labels=np.arange(NUM_CLASSES),
                                target_names=CLASS_NAMES, digits=4, zero_division=0))
    print("Per-class ROC-AUC: " + ", ".join(f"{c} {v:.4f}" for c, v in per_class_auc.items()))

    # Confusion matrix: rows = actual class, columns = predicted class.
    # The diagonal = correct predictions; everything else = mistakes.
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(NUM_CLASSES))
    print("\nConfusion matrix (rows = actual, columns = predicted):")
    print(pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_string())
    save_confusion_matrix(cm)

    # Save one row per test image: true class, predicted class, confidence, 7 probabilities
    pred_df = pd.DataFrame({
        "image_id": test_df["image_id"],
        "true_class": [CLASS_NAMES[i] for i in y_true],
        "predicted_class": [CLASS_NAMES[i] for i in y_pred],
        "confidence": probs.max(axis=1).round(6),
        "correct": y_true == y_pred,
    })
    for i, cls in enumerate(CLASS_NAMES):
        pred_df[f"prob_{cls}"] = probs[:, i].round(6)
    pred_df.to_csv(config.METRICS_DIR / "test_predictions.csv", index=False)

    # ---- Final summary --------------------------------------------------
    # STEP 10: print and save the final results (only real values, nothing hard-coded)
    minutes = (time.time() - t_start) / 60
    pct = lambda v: f"{100 * v:.2f}%"  # noqa: E731
    summary = f"""
==================================================
HAM10000 EFFICIENTNETB0 RESULTS
==================================================
Model            : EfficientNetB0 + ImageNet ({config.MODEL_NAME})
Input            : 224 x 224 x 3
Classes          : {NUM_CLASSES} ({', '.join(CLASS_NAMES)})
Train            : {len(train_df)} images (90% of original 80% train split, lesion-level)
Validation       : {len(val_df)} images (10% of training split, lesion-level)
Test             : {len(test_df)} images (original 20% split, unseen until now)
Stage 1          : Frozen backbone, head trained ({len(hist1)} epochs)
Stage 2          : Fine-tuned block5a..top, BN frozen ({len(hist2)} epochs)
Best checkpoint  : {state['best_where']} (val macro F1 {state['best_f1']:.4f})
Device           : {'GPU' if has_gpu else 'CPU'} | batch size {batch_size} | {minutes:.1f} min

Test Loss          : {metrics['test_loss']:.4f}
Test Accuracy      : {pct(metrics['test_accuracy'])}
Balanced Accuracy  : {pct(metrics['balanced_accuracy'])}
Macro Precision    : {pct(metrics['macro_precision'])}
Macro Recall       : {pct(metrics['macro_recall'])}
Macro F1           : {pct(metrics['macro_f1'])}
Weighted Precision : {pct(metrics['weighted_precision'])}
Weighted Recall    : {pct(metrics['weighted_recall'])}
Weighted F1        : {pct(metrics['weighted_f1'])}
Macro ROC-AUC (OvR): {metrics['macro_roc_auc_ovr']:.4f}
==================================================
Outputs describe a "Predicted class", not a clinical diagnosis.
"""
    print(summary)
    with open(config.METRICS_DIR / "results_summary.txt", "w", encoding="utf-8") as fh:
        fh.write(summary)


# Run main() only when this file is started directly (python src/train.py)
if __name__ == "__main__":
    main()
