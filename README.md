# Skin Cancer Detection System

An explainable AI system that classifies dermoscopic skin lesion images into 7 diagnostic categories using deep learning (CNN transfer learning), visualizes *why* the model made its decision with Grad-CAM, and explains the result in plain language through an LLM layer.

> **Academic project**: developed at IIIT Sri City under the guidance of Dr. Lavanya Madhuri.
> **Disclaimer:** This is an educational project, not a medical device. It must not be used for real diagnosis or treatment decisions. Always consult a qualified dermatologist.

---

## Table of Contents

1. [Overview](#overview)
2. [Dataset](#dataset)
3. [Project Journey](#project-journey)
4. [System Architecture](#system-architecture)
5. [Tech Stack](#tech-stack)
6. [Project Structure](#project-structure)
7. [Setup and Installation](#setup-and-installation)
8. [Usage](#usage)
9. [Handling Class Imbalance](#handling-class-imbalance)
10. [Explainability (XAI)](#explainability-xai)
11. [Evaluation](#evaluation)
12. [Current Status and Roadmap](#current-status-and-roadmap)
13. [Key Learnings](#key-learnings)
14. [Acknowledgements](#acknowledgements)

---

## Overview

Skin cancer is among the most common cancers, and early detection greatly improves outcomes. This project builds an end-to-end pipeline that:

- Takes a dermoscopic image (and optional patient metadata: age, sex, body site)
- Predicts one of 7 lesion types
- Highlights the image regions that influenced the prediction (Grad-CAM)
- Generates a plain-language explanation of the predicted condition and precautions
- Presents everything in a simple web app

The project is designed to be understandable to both technical and non-technical audiences, so every component has a clear purpose.

---

## Dataset

**HAM10000** ("Human Against Machine with 10000 training images"), from Kaggle.

| Property | Value |
|---|---|
| Images | 10,015 dermoscopic JPEGs |
| Resolution | 600 x 450 px |
| Classes | 7 |
| Structure | Two image folders + one metadata CSV |

**The 7 classes**

| Code | Diagnosis |
|---|---|
| `nv` | Melanocytic nevi (dominant class) |
| `mel` | Melanoma |
| `bkl` | Benign keratosis-like lesions |
| `bcc` | Basal cell carcinoma |
| `akiec` | Actinic keratoses / intraepithelial carcinoma |
| `vasc` | Vascular lesions |
| `df` | Dermatofibroma (rarest class) |

**Important notes**

- Labels are **expert ground truth** (histopathology, confocal microscopy, expert consensus, or follow-up), not model outputs. The data-preparation script only maps image IDs to these existing labels.
- The dataset is **heavily imbalanced** (`nv` dominates, `df` is very rare).
- The pre-flattened `hmnist_*.csv` files are **ignored**; they are incompatible with CNN transfer learning, which needs real images.

---

## Project Journey

The project evolved in stages:

1. **Initial idea: classical ML.** The first plan used Random Forest / SVM / KNN with scikit-learn and SHAP for explainability.
2. **Shift to CNNs.** Image data is best handled by convolutional networks, so the plan moved to transfer learning. Grad-CAM replaced SHAP as the primary explainability method, since SHAP suits tabular/classical models while Grad-CAM is built for CNN image classifiers. The instructor approved the CNN direction with strong XAI.
3. **Differentiation.** Classmates were working on plant-disease detection with federated YOLO pipelines, so this project deliberately focuses on medical imaging with explainability and an LLM guidance layer.
4. **Data preparation.** Metadata CSV read with pandas, image IDs mapped to labels, train/val/test splits created (grouped by lesion to avoid leakage between splits).
5. **Model training.** EfficientNetB0 (TensorFlow/Keras) trained with class-weighted loss.
6. **Improvement experiment (exp1).** After feedback to improve accuracy, training parameters were tuned in a second experiment.
7. **Web application.** A Streamlit app was built combining prediction, explainability, and an LLM explanation.
8. **Extensions planned.** Federated learning simulation, metadata fusion, and uncertainty handling.

---

## System Architecture

```
 Dermoscopic image  (+ optional age / sex / body site)
            |
            v
   Preprocessing (resize, normalize)
            |
            v
   EfficientNetB0 (transfer learning)  -->  7-class prediction + confidence
            |
            +--> Grad-CAM heatmap (where the model looked)
            +--> SHAP (additional explanation)
            |
            v
   LLM layer (Claude)  -->  plain-language explanation + precautions
            |
            v
   Streamlit web app
```

**Pipeline steps**

1. **Data preparation**: pandas + OpenCV; labels mapped from the HAM10000 metadata; lesion-grouped train/val/test split.
2. **CNN classifier**: EfficientNetB0 pretrained on ImageNet, fine-tuned on HAM10000.
3. **Explainability**: Grad-CAM heatmaps overlaid on the input image.
4. **LLM agent layer**: converts the prediction and XAI output into an easy-to-read explanation of the condition and recommended precautions. XAI gives technical grounding; the LLM makes it actionable. They are complementary, not redundant.
5. **Deployment**: Streamlit app (Flask considered as an alternative).

---

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| Deep learning | TensorFlow / Keras (EfficientNetB0; MobileNetV2 considered) |
| Data handling | pandas, OpenCV, NumPy, scikit-learn |
| Explainability | Grad-CAM, SHAP |
| LLM layer | Claude (plain-language explanations) |
| Frontend | Streamlit |
| Planned | Flower + FedAvg for federated learning simulation |
| Dev environment | VS Code with Claude Code |

> The original plan was PyTorch; the implemented model uses TensorFlow/Keras.

---

## Project Structure

Adjust the names below to match your repository.

```
skin-cancer-detection/
|-- data/
|   |-- HAM10000_images_part_1/
|   |-- HAM10000_images_part_2/
|   |-- HAM10000_metadata.csv
|-- scripts/
|   |-- prepare_data.py        # label mapping + lesion-grouped splits
|   |-- train.py               # EfficientNetB0 training (class-weighted loss)
|   |-- evaluate.py            # metrics, confusion matrix
|   |-- gradcam.py             # Grad-CAM utilities
|-- models/                    # saved model weights
|-- app.py                     # Streamlit web app
|-- requirements.txt
|-- README.md
```

---

## Setup and Installation

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd skin-cancer-detection

# 2. Create a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt
```

**Dataset:** download HAM10000 from Kaggle and place the two image folders and the metadata CSV inside `data/`.

**LLM explanations:** set your API key as an environment variable before running the app.

```bash
set ANTHROPIC_API_KEY=your_key_here        # Windows (cmd)
# export ANTHROPIC_API_KEY=your_key_here   # macOS / Linux
```

---

## Usage

**1. Prepare the data**
```bash
python scripts/prepare_data.py
```

**2. Train the model**
```bash
python scripts/train.py
```

**3. Evaluate**
```bash
python scripts/evaluate.py
```

**4. Launch the web app**
```bash
streamlit run app.py
```

In the app:
1. Upload a dermoscopic image
2. Optionally enter age, sex, and body site
3. View the predicted class and confidence
4. View the Grad-CAM heatmap (and SHAP)
5. Read the plain-language explanation and precautions

---

## Handling Class Imbalance

HAM10000 is dominated by `nv`, so naive training would favor that class. Two measures are used:

- **Lesion-grouped splitting**: images of the same lesion stay in the same split, preventing data leakage and over-optimistic accuracy. Class balance across splits should also be verified (stratification).
- **Class-weighted loss**: rarer classes (e.g., `df`, `vasc`, `akiec`) get higher weight during training.

Stratified/grouped splitting alone is necessary but not sufficient; the loss must account for imbalance too.

---

## Explainability (XAI)

- **Grad-CAM** produces a heatmap showing which regions of the lesion image most influenced the CNN's prediction. This lets users and evaluators check that the model focuses on the lesion rather than background artifacts.
- **SHAP** is included in the app as an additional explanation view.
- **LLM layer** translates the result into plain language, covering what the predicted condition is and what precautions to take.

---

## Evaluation

Accuracy alone is misleading on an imbalanced medical dataset. Recommended metrics:

- Confusion matrix
- Per-class precision, recall, and F1 (especially **recall for melanoma**, since missing a melanoma is the costliest error)
- Macro-averaged F1
- Comparison between the baseline model and the exp1 (tuned) model

| Model | Accuracy | Macro F1 | Melanoma recall |
|---|---|---|---|
| Baseline | _fill in_ | _fill in_ | _fill in_ |
| exp1 (tuned) | _fill in_ | _fill in_ | _fill in_ |

---

## Current Status and Roadmap

**Completed**
- [x] Dataset study and class analysis
- [x] Data preparation scripts with lesion-grouped splits
- [x] EfficientNetB0 trained with class-weighted loss
- [x] Parameter-tuning experiment (exp1) for improved accuracy
- [x] Streamlit app: upload, optional metadata, prediction, Grad-CAM, SHAP, LLM explanation

**Planned / in progress**
- [ ] Full evaluation report (confusion matrix, per-class recall, especially melanoma)
- [ ] Confidence threshold / uncertainty handling ("consult a doctor" for low-confidence cases)
- [ ] Multimodal fusion of image features with age/sex/body-site metadata
- [ ] Federated learning simulation with Flower + FedAvg (rounds, clients, and data partitioning to be defined)
- [ ] Viva preparation: clear explanation of every pipeline component

---

## Key Learnings

- Labels come from **experts**, not the model; the preparation script just reads them.
- **Grad-CAM** suits CNN image classifiers; **SHAP** suits tabular/classical ML.
- XAI and the LLM layer complement each other: technical grounding plus actionable plain-language guidance.
- Class imbalance is a **training** problem as well as a splitting problem.
- On medical data, **recall on dangerous classes** matters more than overall accuracy.

---

## Acknowledgements

- **Guide:** Dr. Lavanya Madhuri, IIIT Sri City
- **Dataset:** Tschandl, P., Rosendahl, C., & Kittler, H. (2018). *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.* Scientific Data.
- Pretrained weights: ImageNet (via Keras Applications)

---

**Author:** Pinninti Sarath Chandra, B.Tech CSE, IIIT Sri City
