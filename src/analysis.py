"""
Generalization, statistics and performance report for the saved model.

  1. DATASET STATISTICS  - images, lesions, class balance, patient metadata
  2. GENERALIZATION      - the same saved model scored on train / validation / test
  3. PERFORMANCE         - test metrics with 95% confidence intervals, comparison
                           with simple baselines, per-class results, ROC-AUC,
                           confidence, model size and prediction speed

Nothing is retrained and the original result files are not changed. New files:
  results/metrics/generalization.csv, results/metrics/test_metrics_ci.csv,
  results/metrics/per_class_ci.csv
  results/figures/generalization.png, results/figures/roc_curves.png,
  results/figures/per_class_recall_ci.png

Run:  python src/analysis.py      (or  .\run.bat report)
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import sys
import time

import numpy as np
import pandas as pd

import config
from config import CLASS_NAMES, NUM_CLASSES
from utils import banner, make_dataset, count_params
from train import list_split_images, attach_lesion_ids, split_train_val

N_BOOTSTRAP = 1000

# Chart colours (validated reference palette, light mode)
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]   # train, validation, test


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------
def core_metrics(y_true, probs):
    """Accuracy, balanced accuracy, macro/weighted F1 and loss for one split."""
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    y_pred = probs.argmax(axis=1)
    # Cross-entropy loss: how much probability the model gave to the correct class
    # (lower is better). Plain loss - no class weights, augmentation or dropout.
    p_true = np.clip(probs[np.arange(len(y_true)), y_true], 1e-7, 1.0)
    return {
        "loss": float(-np.log(p_true).mean()),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def bootstrap_ci(y_true, probs, seed=config.SEED):
    """95% confidence intervals by resampling the test set N_BOOTSTRAP times."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    n = len(y_true)
    samples = {k: [] for k in ("accuracy", "balanced_accuracy", "macro_f1",
                               "weighted_f1", "macro_roc_auc")}
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, n)          # draw n test images with replacement
        yt, pr = y_true[idx], probs[idx]
        m = core_metrics(yt, pr)
        for k in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"):
            samples[k].append(m[k])
        try:
            samples["macro_roc_auc"].append(
                roc_auc_score(yt, pr, multi_class="ovr", average="macro"))
        except ValueError:                   # a class missing from this resample
            pass
    return {k: (np.percentile(v, 2.5), np.percentile(v, 97.5)) for k, v in samples.items()}


def wilson_ci(k, n, z=1.96):
    """95% confidence interval for a proportion k/n (Wilson score interval)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


def pct(v):
    return f"{100 * v:.2f}%"


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_generalization(gen_df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced accuracy"),
               ("macro_f1", "Macro F1")]
    splits = ["Train", "Validation", "Test"]
    fig, ax = plt.subplots(figsize=(9, 4.8), facecolor=SURFACE)
    _style(ax)
    width = 0.26
    x = np.arange(len(metrics))
    for i, split in enumerate(splits):
        vals = [gen_df.loc[split, m] * 100 for m, _ in metrics]
        bars = ax.bar(x + (i - 1) * width, vals, width, color=SERIES[i], label=split,
                      edgecolor=SURFACE, linewidth=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}", ha="center",
                    va="bottom", fontsize=8.5, color=TEXT_2)
    ax.set_xticks(x, [label for _, label in metrics], color=TEXT, fontsize=10)
    ax.set_ylim(0, 105)
    ax.set_ylabel("%", color=TEXT_2)
    ax.set_title("Generalization: same model on train, validation and test",
                 loc="left", color=TEXT, fontsize=12, pad=14)
    ax.legend(frameon=False, loc="upper right", ncol=3, labelcolor=TEXT_2, fontsize=9)
    fig.tight_layout()
    out = config.FIGURES_DIR / "generalization.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out


def plot_roc(y_true, probs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, roc_auc_score

    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4), facecolor=SURFACE, sharex=True, sharey=True)
    for i, ax in enumerate(axes.flat):
        if i >= NUM_CLASSES:
            ax.axis("off")
            continue
        _style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        yt = (y_true == i).astype(int)
        fpr, tpr, _ = roc_curve(yt, probs[:, i])
        auc = roc_auc_score(yt, probs[:, i])
        ax.plot([0, 1], [0, 1], linestyle="--", color="#b5b4ae", linewidth=1)
        ax.plot(fpr, tpr, color=SERIES[0], linewidth=2)
        ax.set_title(f"{CLASS_NAMES[i]}   AUC {auc:.3f}", loc="left", color=TEXT, fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
    for ax in axes[1]:
        ax.set_xlabel("False positive rate", color=TEXT_2, fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("True positive rate", color=TEXT_2, fontsize=9)
    fig.suptitle("ROC curve per class (test set, one class vs the rest)", x=0.01, ha="left",
                 color=TEXT, fontsize=12)
    fig.tight_layout()
    out = config.FIGURES_DIR / "roc_curves.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out


def plot_recall_ci(per_class_df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.8), facecolor=SURFACE)
    _style(ax)
    x = np.arange(NUM_CLASSES)
    rec = per_class_df["recall"].values * 100
    lo = per_class_df["recall_ci_low"].values * 100
    hi = per_class_df["recall_ci_high"].values * 100
    ax.bar(x, rec, 0.55, color=SERIES[0], edgecolor=SURFACE, linewidth=2)
    ax.errorbar(x, rec, yerr=[rec - lo, hi - rec], fmt="none", ecolor=TEXT_2,
                elinewidth=1.2, capsize=4)
    for xi, v, h in zip(x, rec, hi):
        ax.text(xi, h + 2, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.5, color=TEXT_2)
    labels = [f"{c}\n(n={n})" for c, n in zip(CLASS_NAMES, per_class_df["support"])]
    ax.set_xticks(x, labels, color=TEXT, fontsize=9)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Recall (%)", color=TEXT_2)
    ax.set_title("Per-class recall on the test set, with 95% confidence interval",
                 loc="left", color=TEXT, fontsize=12, pad=14)
    fig.tight_layout()
    out = config.FIGURES_DIR / "per_class_recall_ci.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    import keras
    from scipy.stats import binomtest
    from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, f1_score

    if not config.MODEL_PATH.exists():
        sys.exit(f"Model not found: {config.MODEL_PATH} (run .\\run.bat to train first)")
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)

    # Same images and same train/validation split as train.py (same seed 42)
    train_all = attach_lesion_ids(list_split_images("train"), "train")
    test_df = attach_lesion_ids(list_split_images("test"), "test")
    train_df, val_df = split_train_val(train_all)
    splits = {"Train": train_df, "Validation": val_df, "Test": test_df}

    # =====================================================================
    # 1. DATASET STATISTICS
    # =====================================================================
    banner("1. DATASET STATISTICS")
    all_df = pd.concat(splits.values(), ignore_index=True)
    n_images = len(all_df)
    lesion_counts = all_df["lesion_id"].value_counts()
    print(f"Total images            : {n_images:,}")
    print(f"Distinct lesions        : {len(lesion_counts):,}")
    print(f"Lesions with >1 photo   : {(lesion_counts > 1).sum():,} "
          f"({(lesion_counts > 1).mean():.1%})  -> why the split is done by lesion")
    for name, df in splits.items():
        print(f"  {name:<11}: {len(df):>5,} images ({len(df) / n_images:5.1%}), "
              f"{df['lesion_id'].nunique():>5,} lesions")
    print("  Lesions shared between train/val/test: "
          f"{len(set(train_df.lesion_id) & set(val_df.lesion_id)) + len(set(train_df.lesion_id) & set(test_df.lesion_id)) + len(set(val_df.lesion_id) & set(test_df.lesion_id))}")

    sizes_csv = config.LOGS_DIR / "image_validation_report.csv"
    if sizes_csv.exists():
        sizes = pd.read_csv(sizes_csv).groupby(["width", "height"]).size()
        print("Image size (W x H)      : " + ", ".join(f"{w}x{h} ({n:,} images)"
                                                       for (w, h), n in sizes.items()))

    print("\nClass distribution (images):")
    print(f"{'Class':<7}{'Train':>8}{'Val':>7}{'Test':>7}{'Total':>8}{'Share':>8}")
    for i, cls in enumerate(CLASS_NAMES):
        t, v, s = [(df.label == i).sum() for df in splits.values()]
        print(f"{cls:<7}{t:>8}{v:>7}{s:>7}{t + v + s:>8}{(t + v + s) / n_images:>8.1%}")
    totals = all_df["label"].value_counts()
    print(f"Imbalance (largest : smallest class) = {totals.max() / totals.min():.1f} : 1")

    if config.METADATA_CSV.exists():
        meta = pd.read_csv(config.METADATA_CSV)
        print("\nPatient metadata (all 10,015 images):")
        print(f"  Age        : mean {meta['age'].mean():.1f} years, SD {meta['age'].std():.1f}, "
              f"range {meta['age'].min():.0f}-{meta['age'].max():.0f} "
              f"({meta['age'].isna().sum()} missing)")
        sex = meta["sex"].value_counts(normalize=True)
        print("  Sex        : " + ", ".join(f"{k} {v:.1%}" for k, v in sex.items()))
        dxt = meta["dx_type"].value_counts(normalize=True)
        names = {"histo": "histopathology", "follow_up": "follow-up",
                 "consensus": "expert consensus", "confocal": "confocal microscopy"}
        print("  Label from : " + ", ".join(f"{names.get(k, k)} {v:.1%}" for k, v in dxt.items()))
        loc = meta["localization"].value_counts(normalize=True).head(3)
        print("  Top sites  : " + ", ".join(f"{k} {v:.1%}" for k, v in loc.items()))

    # =====================================================================
    # Predict every split with the saved model (no augmentation anywhere)
    # =====================================================================
    banner("PREDICTING TRAIN / VALIDATION / TEST WITH THE SAVED MODEL")
    model = keras.models.load_model(config.MODEL_PATH)
    probs, y = {}, {}
    for name, df in splits.items():
        ds = make_dataset(df, config.BATCH_SIZE, training=False)
        start = time.time()
        probs[name] = model.predict(ds, verbose=0)
        y[name] = df["label"].values
        print(f"  {name:<11}: {len(df):>5,} images predicted in {time.time() - start:5.1f} s")

    # =====================================================================
    # 2. GENERALIZATION
    # =====================================================================
    banner("2. GENERALIZATION (same saved model, no augmentation)")
    gen = {name: core_metrics(y[name], probs[name]) for name in splits}
    gen_df = pd.DataFrame(gen).T
    gen_df.index.name = "split"
    print(f"{'Split':<12}{'Images':>8}{'Loss':>9}{'Accuracy':>11}{'Bal. acc':>11}"
          f"{'Macro F1':>11}{'Wtd F1':>10}")
    for name, df in splits.items():
        g = gen[name]
        print(f"{name:<12}{len(df):>8,}{g['loss']:>9.4f}{pct(g['accuracy']):>11}"
              f"{pct(g['balanced_accuracy']):>11}{pct(g['macro_f1']):>11}{pct(g['weighted_f1']):>10}")

    gap_acc = gen["Train"]["accuracy"] - gen["Test"]["accuracy"]
    gap_f1 = gen["Train"]["macro_f1"] - gen["Test"]["macro_f1"]
    val_test_f1 = gen["Validation"]["macro_f1"] - gen["Test"]["macro_f1"]
    print(f"\nTrain - Test gap      : accuracy {100 * gap_acc:+.2f} points, "
          f"macro F1 {100 * gap_f1:+.2f} points")
    print(f"Validation - Test gap : macro F1 {100 * val_test_f1:+.2f} points")
    print("Reading it: a train-test gap means the model fits its training images better\n"
          "than new ones (some overfitting). Validation and test being close means the\n"
          "validation set was a fair guide for choosing the model.")

    print("\nPer-class F1 on each split:")
    print(f"{'Class':<7}{'Train':>9}{'Val':>9}{'Test':>9}")
    per_split_f1 = {name: f1_score(y[name], probs[name].argmax(1), labels=np.arange(NUM_CLASSES),
                                   average=None, zero_division=0) for name in splits}
    for i, cls in enumerate(CLASS_NAMES):
        print(f"{cls:<7}" + "".join(f"{per_split_f1[n][i]:>9.3f}" for n in splits))
    for n in splits:
        for i, cls in enumerate(CLASS_NAMES):
            gen_df.loc[n, f"f1_{cls}"] = per_split_f1[n][i]
    gen_df.to_csv(config.METRICS_DIR / "generalization.csv")

    # =====================================================================
    # 3. PERFORMANCE (test set)
    # =====================================================================
    banner("3. PERFORMANCE ON THE TEST SET (with 95% confidence intervals)")
    yt, pt = y["Test"], probs["Test"]
    yp = pt.argmax(axis=1)
    test = gen["Test"]
    test["macro_roc_auc"] = roc_auc_score(yt, pt, multi_class="ovr", average="macro")
    ci = bootstrap_ci(yt, pt)
    rows = []
    print(f"Bootstrap: {N_BOOTSTRAP} resamples of the {len(yt):,} test images\n")
    print(f"{'Metric':<20}{'Value':>10}{'95% CI':>22}")
    for key, label in [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced accuracy"),
                       ("macro_f1", "Macro F1"), ("weighted_f1", "Weighted F1"),
                       ("macro_roc_auc", "Macro ROC-AUC")]:
        lo, hi = ci[key]
        if key == "macro_roc_auc":
            print(f"{label:<20}{test[key]:>10.4f}{f'{lo:.4f} - {hi:.4f}':>22}")
        else:
            print(f"{label:<20}{pct(test[key]):>10}{f'{pct(lo)} - {pct(hi)}':>22}")
        rows.append({"metric": key, "value": test[key], "ci_low": lo, "ci_high": hi})
    pd.DataFrame(rows).to_csv(config.METRICS_DIR / "test_metrics_ci.csv", index=False)

    # ---- Baselines ------------------------------------------------------
    print("\nComparison with simple baselines (same test set):")
    majority = np.bincount(y["Train"]).argmax()          # nv, from training data
    maj_pred = np.full_like(yt, majority)
    maj_acc = (maj_pred == yt).mean()
    maj_f1 = f1_score(yt, maj_pred, average="macro", zero_division=0)
    prior = np.bincount(y["Train"], minlength=NUM_CLASSES) / len(y["Train"])
    test_share = np.bincount(yt, minlength=NUM_CLASSES) / len(yt)
    # Random guessing with the training class frequencies: for class i the expected
    # precision is its test share and the expected recall is its training share
    rand_acc = float((prior * test_share).sum())
    rand_f1 = float(np.mean(2 * prior * test_share / (prior + test_share)))
    print(f"{'Model':<36}{'Accuracy':>10}{'Macro F1':>10}")
    print(f"{'Always predict nv (majority)':<36}{pct(maj_acc):>10}{pct(maj_f1):>10}")
    print(f"{'Random guess by class frequency':<36}{pct(rand_acc):>10}{pct(rand_f1):>10}")
    print(f"{'EfficientNetB0 (this model)':<36}{pct(test['accuracy']):>10}{pct(test['macro_f1']):>10}")
    n_correct = int((yp == yt).sum())
    p_val = binomtest(n_correct, len(yt), maj_acc, alternative="greater").pvalue
    print(f"Binomial test, model accuracy > always-nv accuracy: p = {p_val:.2e} "
          f"({'significant' if p_val < 0.05 else 'not significant'} at 0.05)")

    # ---- Per-class with confidence intervals ----------------------------
    print("\nPer-class results on the test set:")
    prec, rec, f1, sup = precision_recall_fscore_support(yt, yp, labels=np.arange(NUM_CLASSES),
                                                         zero_division=0)
    per_rows = []
    print(f"{'Class':<7}{'n':>6}{'Precision':>11}{'Recall':>9}{'Recall 95% CI':>18}{'F1':>8}{'ROC-AUC':>9}")
    for i, cls in enumerate(CLASS_NAMES):
        k = int(((yp == i) & (yt == i)).sum())
        lo, hi = wilson_ci(k, int(sup[i]))
        auc = roc_auc_score((yt == i).astype(int), pt[:, i])
        print(f"{cls:<7}{sup[i]:>6}{prec[i]:>11.3f}{rec[i]:>9.3f}"
              f"{f'{lo:.2f} - {hi:.2f}':>18}{f1[i]:>8.3f}{auc:>9.3f}")
        per_rows.append({"class": cls, "support": int(sup[i]), "precision": prec[i],
                         "recall": rec[i], "recall_ci_low": lo, "recall_ci_high": hi,
                         "f1": f1[i], "roc_auc": auc})
    per_class_df = pd.DataFrame(per_rows)
    per_class_df.to_csv(config.METRICS_DIR / "per_class_ci.csv", index=False)
    print("Small classes (vasc n=32, df n=28) have wide intervals: their scores are less certain.")

    # ---- Confidence -----------------------------------------------------
    conf = pt.max(axis=1)
    right = yp == yt
    print(f"\nModel confidence: correct predictions {conf[right].mean():.1%} on average, "
          f"wrong predictions {conf[~right].mean():.1%}")
    for t in (0.5, 0.7, 0.9):
        m = conf >= t
        print(f"  confidence >= {t:.0%}: {m.mean():5.1%} of test images, accuracy {right[m].mean():.1%}")

    # ---- Model size and speed -------------------------------------------
    total, trainable, frozen = count_params(model)
    size_mb = config.MODEL_PATH.stat().st_size / 1e6
    test_ds = make_dataset(test_df, config.BATCH_SIZE, training=False)
    model.predict(test_ds.take(1), verbose=0)                 # warm-up
    start = time.time()
    model.predict(test_ds, verbose=0)
    secs = time.time() - start
    print(f"\nModel size           : {total:,} parameters, {size_mb:.1f} MB file")
    print(f"Prediction speed     : {1000 * secs / len(test_df):.1f} ms per image "
          f"({len(test_df) / secs:.0f} images/s, CPU, batch {config.BATCH_SIZE}, images cached)")

    # ---- Charts ---------------------------------------------------------
    banner("CHARTS SAVED")
    for path in (plot_generalization(gen_df), plot_roc(yt, pt), plot_recall_ci(per_class_df)):
        print(f"  {path}")
    print("Tables saved: results/metrics/generalization.csv, test_metrics_ci.csv, per_class_ci.csv")
    print('\nOutputs describe a "Predicted class", not a clinical diagnosis.')


if __name__ == "__main__":
    main()
