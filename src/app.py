"""
Streamlit web app for HAM10000-EfficientNetB0-7Class.

Usage:
    python -m streamlit run src/app.py

The output is a "Predicted class" from a research model, NOT a clinical diagnosis.
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import streamlit as st

import config
from config import CLASS_DESCRIPTIONS
from predict import load_model, predict_image

st.set_page_config(page_title=config.MODEL_NAME, layout="centered")
st.title("Skin Lesion Classifier")
st.caption(f"{config.MODEL_NAME} - research use only, not a medical diagnosis.")


@st.cache_resource
def get_model():
    return load_model()


get_model()

uploaded = st.file_uploader("Upload a dermoscopy image", type=["jpg", "jpeg", "png"])
if uploaded is not None:
    st.image(uploaded, caption=uploaded.name, use_container_width=True)
    with st.spinner("Predicting..."):
        predicted, confidence, all_probs = predict_image(uploaded)

    st.subheader(f"Predicted class: {predicted} ({CLASS_DESCRIPTIONS[predicted]})")
    st.metric("Confidence", f"{confidence * 100:.2f}%")

    st.write("All probabilities:")
    rows = sorted(all_probs.items(), key=lambda kv: kv[1], reverse=True)
    st.table(
        {
            "Class": [cls for cls, _ in rows],
            "Description": [CLASS_DESCRIPTIONS[cls] for cls, _ in rows],
            "Probability": [f"{p * 100:.2f}%" for _, p in rows],
        }
    )
