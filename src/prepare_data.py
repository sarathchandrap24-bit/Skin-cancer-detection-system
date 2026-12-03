"""
HAM10000 Dataset Preparation Pipeline
======================================
PART 1: Label images using pandas, based on EXISTING ground-truth labels
         already present in HAM10000_metadata.csv (the "dx" column).
         This is data labeling / organization, NOT AI-based classification.
PART 2: Physically copy images into per-class subfolders based on those
         labels, so the folder structure itself is human-browsable and
         ready to be fed into an ImageFolder-style CNN data loader later.

Run:  python src/prepare_data.py
"""

import os
import sys
import shutil

# ---------------------------------------------------------------------------
# 0. Dependency check
# ---------------------------------------------------------------------------
missing = []
try:
    import pandas as pd
except ImportError:
    missing.append("pandas")

try:
    import sklearn  # noqa: F401
    from sklearn.model_selection import train_test_split
except ImportError:
    missing.append("scikit-learn")

try:
    import PIL  # noqa: F401
except ImportError:
    missing.append("pillow")

if missing:
    print("The following required packages are missing:")
    print("  " + ", ".join(missing))
    print("\nInstall them with:")
    print(f"  pip install {' '.join(missing)}")
    sys.exit(1)

print("All required packages (pandas, scikit-learn, pillow) are installed.\n")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
import config  # noqa: E402

METADATA_CSV = str(config.METADATA_CSV)
IMAGE_DIRS = [str(config.RAW_IMAGES_DIR)]
SORTED_DIR = str(config.SORTED_DIR)
CSV_DIR = str(config.SPLITS_DIR)

# Ground-truth diagnosis code -> readable class name
DX_TO_LABEL = {
    "mel": "Melanoma",
    "bcc": "Basal_Cell_Carcinoma",
    "akiec": "Actinic_Keratoses",
    "bkl": "Benign_Keratosis",
    "df": "Dermatofibroma",
    "nv": "Melanocytic_Nevus",
    "vasc": "Vascular_Lesion",
}

RANDOM_STATE = 42
TRAIN_FRAC = 0.8
VAL_FRAC = 0.1
TEST_FRAC = 0.1

# ===========================================================================
# PART 1 — Label images using pandas (ground-truth mapping, no ML involved)
# ===========================================================================
print("=" * 70)
print("PART 1: Labeling images from existing ground-truth metadata")
print("=" * 70)

# Step 1: Load metadata
print(f"\n[1/8] Loading metadata from: {METADATA_CSV}")
df = pd.read_csv(METADATA_CSV)
print(f"      Loaded {len(df)} rows.")

# Step 2: Build image_id -> full file path lookup by scanning both folders
print("\n[2/8] Scanning image folders to build image_id -> path lookup...")
image_path_lookup = {}
for img_dir in IMAGE_DIRS:
    if not os.path.isdir(img_dir):
        print(f"      WARNING: folder not found: {img_dir}")
        continue
    for fname in os.listdir(img_dir):
        if fname.lower().endswith((".jpg", ".jpeg")):
            image_id = os.path.splitext(fname)[0]
            image_path_lookup[image_id] = os.path.join(img_dir, fname)
print(f"      Found {len(image_path_lookup)} image files across both folders.")

# Step 3: Add label_name and image_path columns using the ground-truth mapping
print("\n[3/8] Mapping 'dx' codes to readable label names and resolving image paths...")
df["label_name"] = df["dx"].map(DX_TO_LABEL)
df["image_path"] = df["image_id"].map(image_path_lookup)

# Step 4: Drop rows with no matching image file
n_before = len(df)
df = df.dropna(subset=["image_path", "label_name"]).reset_index(drop=True)
n_after = len(df)
print(f"\n[4/8] Dropped {n_before - n_after} rows with no matching image file "
      f"(or unmapped dx code). Remaining rows: {n_after}")

# Step 5: Class-wise breakdown
print("\n[5/8] Class-wise breakdown (most to least common):")
counts = df["label_name"].value_counts()
percentages = (counts / len(df) * 100).round(2)
breakdown = pd.DataFrame({"count": counts, "percent": percentages})
print(breakdown.to_string())

# Step 6: Dictionary of 7 separate DataFrames, one per lesion type
print("\n[6/8] Splitting into per-class DataFrames...")
class_dataframes = {
    label: df[df["label_name"] == label].reset_index(drop=True)
    for label in DX_TO_LABEL.values()
    if label in df["label_name"].unique()
}
for label, sub_df in class_dataframes.items():
    print(f"      {label}: {len(sub_df)} images")

# Step 7: Stratified 80/10/10 train/val/test split
print("\n[7/8] Performing stratified 80/10/10 train/val/test split...")
train_df, temp_df = train_test_split(
    df,
    test_size=(VAL_FRAC + TEST_FRAC),
    stratify=df["label_name"],
    random_state=RANDOM_STATE,
)
val_df, test_df = train_test_split(
    temp_df,
    test_size=(TEST_FRAC / (VAL_FRAC + TEST_FRAC)),
    stratify=temp_df["label_name"],
    random_state=RANDOM_STATE,
)
print(f"      Train: {len(train_df)} ({len(train_df)/len(df)*100:.1f}%)")
print(f"      Val:   {len(val_df)} ({len(val_df)/len(df)*100:.1f}%)")
print(f"      Test:  {len(test_df)} ({len(test_df)/len(df)*100:.1f}%)")

# Step 8: Save CSVs
print("\n[8/8] Saving labeled CSVs...")
os.makedirs(CSV_DIR, exist_ok=True)
full_csv = os.path.join(CSV_DIR, "ham10000_full_labels.csv")
train_csv = os.path.join(CSV_DIR, "ham10000_train.csv")
val_csv = os.path.join(CSV_DIR, "ham10000_val.csv")
test_csv = os.path.join(CSV_DIR, "ham10000_test.csv")

df.to_csv(full_csv, index=False)
train_df.to_csv(train_csv, index=False)
val_df.to_csv(val_csv, index=False)
test_df.to_csv(test_csv, index=False)

print(f"      Saved: {full_csv}")
print(f"      Saved: {train_csv}")
print(f"      Saved: {val_csv}")
print(f"      Saved: {test_csv}")

# ===========================================================================
# PART 2 — Physical subfolder organization (copy, never move/delete)
# ===========================================================================
print("\n" + "=" * 70)
print("PART 2: Organizing images into per-class subfolders (COPY only)")
print("=" * 70)

# Step 9: Create HAM10000_sorted folder
print(f"\n[1/4] Creating base sorted folder: {SORTED_DIR}")
os.makedirs(SORTED_DIR, exist_ok=True)

# Step 10: Create 7 class subfolders
print("\n[2/4] Creating 7 class subfolders...")
for label in DX_TO_LABEL.values():
    class_dir = os.path.join(SORTED_DIR, label)
    os.makedirs(class_dir, exist_ok=True)
    print(f"      Created/verified: {class_dir}")

# Step 11: Copy each image into its matching class subfolder
print("\n[3/4] Copying images into class subfolders (this may take a while)...")
copied_count = {label: 0 for label in DX_TO_LABEL.values()}
total_processed = 0

for _, row in df.iterrows():
    src_path = row["image_path"]
    label = row["label_name"]
    fname = os.path.basename(src_path)
    dst_path = os.path.join(SORTED_DIR, label, fname)

    # shutil.copy2 preserves file metadata (timestamps etc.); original file
    # is never moved or deleted.
    shutil.copy2(src_path, dst_path)
    copied_count[label] += 1
    total_processed += 1

    if total_processed % 1000 == 0:
        print(f"      ...{total_processed} images copied so far")

print(f"      Finished copying. Total images processed: {total_processed}")

# Step 12: Final summary per subfolder, verify total matches DataFrame rows
print("\n[4/4] Final summary of images per subfolder:")
grand_total = 0
for label in DX_TO_LABEL.values():
    class_dir = os.path.join(SORTED_DIR, label)
    n_files = len([f for f in os.listdir(class_dir) if os.path.isfile(os.path.join(class_dir, f))])
    grand_total += n_files
    print(f"      {label}: {n_files} images")

print(f"\n      Total images in HAM10000_sorted: {grand_total}")
print(f"      Total rows in labeled DataFrame:  {len(df)}")
if grand_total == len(df):
    print("      MATCH CONFIRMED: subfolder image count equals DataFrame row count.")
else:
    print("      WARNING: counts do NOT match — investigate missing/duplicate files.")

# ===========================================================================
# Final explanation for viva/presentation
# ===========================================================================
print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print("""
This script performed DATA LABELING and DATA ORGANIZATION using the
EXISTING GROUND-TRUTH labels already provided in HAM10000_metadata.csv
(the 'dx' column, verified by histopathology/expert consensus per the
HAM10000 dataset documentation). No model made any predictions here —
we simply:
  1. Mapped known diagnosis codes (mel, bcc, akiec, bkl, df, nv, vasc)
     to human-readable class names using a fixed dictionary lookup.
  2. Matched each image file to its known label via image_id.
  3. Split the labeled data into stratified train/val/test CSVs.
  4. Physically copied images into class-named folders for convenience.

AI-BASED CLASSIFICATION (a CNN learning to PREDICT the dx label from
raw pixels it has never seen a label for) happens LATER, as a separate
model-training step that consumes the CSVs / folder structure produced
here as its input.
""")
