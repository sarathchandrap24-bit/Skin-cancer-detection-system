# HAM10000 Skin-Lesion Classification (EfficientNetB0)

7-class skin-lesion classifier trained on HAM10000 with transfer learning.
Model name: **HAM10000-EfficientNetB0-7Class**. The model outputs a *predicted class*, not a clinical diagnosis.

## Project structure

```
├── data/
│   ├── raw/                  untouched originals (images/, HAM10000_metadata.csv, hmnist/)
│   ├── processed/            HAM10000_sorted/ (class folders from prepare_data.py)
│   └── splits/               HAM10000_Split/ (train/ + test/, lesion-level 80/20) + split CSVs
├── src/
│   ├── config.py             all paths and hyperparameters
│   ├── utils.py              preprocessing, tf.data pipeline, plotting
│   ├── prepare_data.py       label images and sort them into class folders
│   ├── split_data.py         lesion-level 80/20 train/test split
│   ├── train.py              training + final test evaluation
│   └── predict.py            single-image prediction
├── scripts/check_gpu.py      environment / GPU check
├── models/                   best_ham10000_efficientnetb0.keras, class_names.json
└── results/
    ├── figures/              training curves, confusion matrices
    ├── metrics/              classification report, test metrics, predictions, history
    └── logs/                 training log, image validation, leakage checks, split used
```

`HAM10000_Split` contains `train/` and `test/` only. The validation set (10% of `train/`) is created
inside `train.py`, split by lesion, so no lesion appears in more than one subset.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r definitions/requirements.txt
python scripts/check_gpu.py
```

## Usage

From the project folder in PowerShell:

```powershell
.\run.bat                              # train + test (backs up old models/results to backups\ first)
.\run.bat test                         # print test accuracy of the saved model (about 30 s)
.\run.bat report                       # generalization + statistics + performance (2-3 min)
.\run.bat predict path\to\image.jpg    # predict one image
.\run.bat check                        # check Python / TensorFlow / GPU
```

To recreate the data split (not normally needed): `.venv\Scripts\python.exe src\split_data.py`

## Model

Input 224×224×3 → EfficientNetB0 (ImageNet) → GlobalAveragePooling → BatchNorm → Dropout(0.30) → Dense(7, softmax)

- Stage 1: backbone frozen, Adam 1e-3, up to 10 epochs
- Stage 2: block5a to top fine-tuned (BatchNorm frozen), Adam 1e-4, up to 30 epochs
- Class weights: square root of sklearn's "balanced" weights; best model chosen by validation macro F1
- Grad-CAM layer: `top_activation` (7×7×1280)

## Results (test set, 1,995 images)

| Accuracy | Balanced acc. | Macro F1 | Weighted F1 | Macro ROC-AUC |
|---|---|---|---|---|
| 80.50% | 63.72% | 65.50% | 80.44% | 0.943 |

Full per-class results are in `results/metrics/classification_report.csv`.
