"""All paths and hyperparameters for the HAM10000 project in one place.

Paths are resolved from the project root, so scripts work from any working directory.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"                     # untouched originals, never edited
RAW_IMAGES_DIR = RAW_DIR / "images"            # ISIC_*.jpg
METADATA_CSV = RAW_DIR / "HAM10000_metadata.csv"
HMNIST_DIR = RAW_DIR / "hmnist"

PROCESSED_DIR = DATA_DIR / "processed"
SORTED_DIR = PROCESSED_DIR / "HAM10000_sorted"  # output of prepare_data.py

SPLITS_DIR = DATA_DIR / "splits"
DATASET_DIR = SPLITS_DIR / "HAM10000_Split"     # train/ + test/ used by train.py
TRAIN_VAL_SPLIT_CSV = SPLITS_DIR / "train_val_split.csv"  # fixed train/validation split

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_FILE = "best_ham10000_efficientnetb0.keras"
MODEL_PATH = MODELS_DIR / MODEL_FILE
CLASS_NAMES_JSON = MODELS_DIR / "class_names.json"

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"
LOGS_DIR = RESULTS_DIR / "logs"

# ---------------------------------------------------------------------------
# Classes (fixed order)
# ---------------------------------------------------------------------------
MODEL_NAME = "HAM10000-EfficientNetB0-7Class"

CLASS_NAMES = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]
CLASS_DESCRIPTIONS = {
    "nv": "Melanocytic nevi",
    "mel": "Melanoma",
    "bkl": "Benign keratosis-like lesions",
    "bcc": "Basal cell carcinoma",
    "akiec": "Actinic keratoses / intraepithelial carcinoma",
    "vasc": "Vascular lesions",
    "df": "Dermatofibroma",
}
NUM_CLASSES = len(CLASS_NAMES)

# ---------------------------------------------------------------------------
# Data / training hyperparameters
# ---------------------------------------------------------------------------
IMAGE_SIZE = (224, 224)
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
SEED = 42

TEST_FRAC = 0.20       # original lesion-level train/test split (split_data.py)
VAL_FRACTION = 0.10    # validation carved from the train folder (lesion-level, train.py)

BATCH_SIZE = 32
FALLBACK_BATCH_SIZE = 16

STAGE1_LR = 1e-3
STAGE1_EPOCHS = 10
STAGE1_PATIENCE = 3

STAGE2_LR = 1e-4
STAGE2_EPOCHS = 30
STAGE2_PATIENCE = 5
STAGE2_FIRST_TRAINABLE_BLOCK = "block5a"  # block5a .. block7a + top_conv are fine-tuned

GRADCAM_LAYER = "top_activation"  # final conv feature map (7 x 7 x 1280)
