"""
HAM10000 Lesion-Level Stratified Train/Test Split
==================================================
Splits the HAM10000 skin-lesion dataset 80/20 (train/test), stratified by
diagnosis class ('dx'), performed at the LESION level (not image level) so
that no lesion_id ever appears in both train and test.

Copies image files (never moves/deletes originals) into:
    data/splits/HAM10000_Split/train/<class>/...
    data/splits/HAM10000_Split/test/<class>/...

and writes train.csv / test.csv with the required columns.

Run:  python src/split_data.py
"""

import os
import sys
import shutil

import config

# ---------------------------------------------------------------------------
# 0. Paths come from config.py
# ---------------------------------------------------------------------------
METADATA_CSV = str(config.METADATA_CSV)
IMAGE_DIRS = [str(config.RAW_IMAGES_DIR)]
OUTPUT_DIR = str(config.DATASET_DIR)

RANDOM_STATE = config.SEED
TEST_FRAC = config.TEST_FRAC  # 20% test, 80% train

CLASSES = config.CLASS_NAMES

# ---------------------------------------------------------------------------
# 1. Dependency check
# ---------------------------------------------------------------------------
missing = []
try:
    import pandas as pd
except ImportError:
    missing.append("pandas")

try:
    from sklearn.model_selection import train_test_split
except ImportError:
    missing.append("scikit-learn")

if missing:
    print("Missing required packages:", ", ".join(missing))
    print(f"Install them with:\n  pip install {' '.join(missing)}")
    sys.exit(1)

# ---------------------------------------------------------------------------
# 2. Load metadata
# ---------------------------------------------------------------------------
print(f"[1/7] Loading metadata from: {METADATA_CSV}")
df = pd.read_csv(METADATA_CSV)
print(f"      {len(df)} rows loaded.")

missing_classes = set(df["dx"].unique()) - set(CLASSES)
if missing_classes:
    print(f"      NOTE: dx values in CSV not in CLASSES list: {missing_classes}")

# ---------------------------------------------------------------------------
# 3. Resolve each image_id to its actual file path
# ---------------------------------------------------------------------------
print("\n[2/7] Scanning image folders to locate files...")
image_path_lookup = {}
for img_dir in IMAGE_DIRS:
    if not os.path.isdir(img_dir):
        print(f"      WARNING: folder not found: {img_dir}")
        continue
    for fname in os.listdir(img_dir):
        if fname.lower().endswith((".jpg", ".jpeg", ".png")):
            image_id = os.path.splitext(fname)[0]
            image_path_lookup[image_id] = os.path.join(img_dir, fname)
print(f"      Found {len(image_path_lookup)} image files on disk.")

df["image_path"] = df["image_id"].map(image_path_lookup)
n_before = len(df)
df = df.dropna(subset=["image_path"]).reset_index(drop=True)
if len(df) < n_before:
    print(f"      Dropped {n_before - len(df)} metadata rows with no matching image file.")

# ---------------------------------------------------------------------------
# 4. Lesion-level stratified split
#
# Each lesion_id can have multiple images (same lesion photographed more
# than once). If we split by image, two images of the same lesion could
# end up one in train and one in test -- that leaks near-duplicate
# information across the split. So instead we:
#   a) Build ONE row per lesion_id (its dx class -- all images of a
#      lesion share the same dx, so this is safe).
#   b) Stratified-split the lesion_ids 80/20 by class.
#   c) Assign every image of a lesion to whichever set its lesion_id
#      landed in.
# ---------------------------------------------------------------------------
print("\n[3/7] Performing lesion-level stratified 80/20 split...")
lesion_df = df.drop_duplicates(subset=["lesion_id"])[["lesion_id", "dx"]].reset_index(drop=True)

train_lesions, test_lesions = train_test_split(
    lesion_df,
    test_size=TEST_FRAC,
    stratify=lesion_df["dx"],
    random_state=RANDOM_STATE,
)
train_lesion_ids = set(train_lesions["lesion_id"])
test_lesion_ids = set(test_lesions["lesion_id"])

train_df = df[df["lesion_id"].isin(train_lesion_ids)].reset_index(drop=True)
test_df = df[df["lesion_id"].isin(test_lesion_ids)].reset_index(drop=True)

print(f"      Lesions -> train: {len(train_lesion_ids)}, test: {len(test_lesion_ids)}")
print(f"      Images  -> train: {len(train_df)}, test: {len(test_df)}")
print("      NOTE: because lesions (not images) were split, and lesions have")
print("      differing numbers of images, per-class image train/test ratios")
print("      may deviate slightly from an exact 80/20 -- this is expected and")
print("      is the correct tradeoff to avoid leaking a lesion across sets.")

# ---------------------------------------------------------------------------
# 5. Copy images into class subfolders (originals untouched)
# ---------------------------------------------------------------------------
print(f"\n[4/7] Creating output folder structure under: {OUTPUT_DIR}")
for split_name in ("train", "test"):
    for cls in CLASSES:
        os.makedirs(os.path.join(OUTPUT_DIR, split_name, cls), exist_ok=True)

print("\n[5/7] Copying images (this may take a while)...")


def copy_split(split_df, split_name):
    count = 0
    for _, row in split_df.iterrows():
        cls = row["dx"]
        if cls not in CLASSES:
            continue
        src = row["image_path"]
        dst = os.path.join(OUTPUT_DIR, split_name, cls, os.path.basename(src))
        shutil.copy2(src, dst)
        count += 1
        if count % 1000 == 0:
            print(f"      [{split_name}] ...{count} images copied so far")
    return count


n_train_copied = copy_split(train_df, "train")
n_test_copied = copy_split(test_df, "test")
print(f"      Finished. Copied {n_train_copied} train images, {n_test_copied} test images.")

# ---------------------------------------------------------------------------
# 6. Save CSVs
# ---------------------------------------------------------------------------
print("\n[6/7] Saving train.csv / test.csv...")
CSV_COLUMNS = ["image_id", "lesion_id", "dx", "dx_type", "age", "sex", "localization"]

train_csv_path = os.path.join(OUTPUT_DIR, "train.csv")
test_csv_path = os.path.join(OUTPUT_DIR, "test.csv")

train_df[CSV_COLUMNS].to_csv(train_csv_path, index=False)
test_df[CSV_COLUMNS].to_csv(test_csv_path, index=False)
print(f"      Saved: {train_csv_path}")
print(f"      Saved: {test_csv_path}")

# ---------------------------------------------------------------------------
# 7. Summary + verification
# ---------------------------------------------------------------------------
print("\n[7/7] Summary and verification")
print("=" * 78)
print(f"{'Class':<8}{'Total':>8}{'Train':>8}{'Test':>8}{'Train %':>10}{'Test %':>10}")
print("-" * 78)

all_ok = True
for cls in CLASSES:
    total = len(df[df["dx"] == cls])
    n_train = len(train_df[train_df["dx"] == cls])
    n_test = len(test_df[test_df["dx"] == cls])
    train_pct = (n_train / total * 100) if total else 0
    test_pct = (n_test / total * 100) if total else 0
    print(f"{cls:<8}{total:>8}{n_train:>8}{n_test:>8}{train_pct:>9.1f}%{test_pct:>9.1f}%")
    if n_train == 0 or n_test == 0:
        all_ok = False

print("-" * 78)
total_all = len(df)
print(f"{'TOTAL':<8}{total_all:>8}{len(train_df):>8}{len(test_df):>8}")
print("=" * 78)

# Verification checks
checks = []

checks.append(("Train + Test == Total", len(train_df) + len(test_df) == total_all))

train_ids = set(train_df["image_id"])
test_ids = set(test_df["image_id"])
checks.append(("No image_id in both train and test", len(train_ids & test_ids) == 0))

checks.append(("No lesion_id in both train and test", len(train_lesion_ids & test_lesion_ids) == 0))

checks.append(("All 7 classes present in train", set(train_df["dx"].unique()) >= set(CLASSES) - missing_classes))
checks.append(("All 7 classes present in test", set(test_df["dx"].unique()) >= set(CLASSES) - missing_classes))

print("\nVerification:")
for label, passed in checks:
    status = "PASS" if passed else "FAIL"
    print(f"  [{status}] {label}")
    all_ok = all_ok and passed

if all_ok:
    print("\nAll checks passed.")
else:
    print("\nSome checks FAILED -- please review the warnings above.")

print("\nOriginal images and HAM10000_metadata.csv were not modified or deleted.")
