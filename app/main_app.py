import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image
import cv2

from core.preprocess import preprocess_image, validate_image
from core.inference import load_model, load_classes, predict_volume
from core.gradcam import generate_gradcam
from core.brain_regions import analyze_brain_regions

# -----------------------------
# CONFIG
# -----------------------------
st.set_page_config(page_title="AD-Detect Pro", layout="wide")

st.title("🧠 AD-Detect Pro")
st.caption("AI-Assisted Alzheimer MRI Analysis System")

# -----------------------------
# SESSION STATE (for reset)
# -----------------------------
if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []

# -----------------------------
# LOAD MODEL
# -----------------------------
model = load_model()
classes = load_classes()

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.header("Patient Information")

patient_name = st.sidebar.text_input("Patient Name")

patient_age = st.sidebar.number_input(
    "Age",
    min_value=1,
    max_value=110,
    value=65
)

uploaded_files = st.sidebar.file_uploader(
    "Upload MRI Images",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True
)

# Save to session
if uploaded_files:
    st.session_state.uploaded_files = uploaded_files

# Buttons
run_diagnosis = st.sidebar.button("Run AI Diagnosis")
clear_data = st.sidebar.button("Clear Data")

# -----------------------------
# CLEAR BUTTON LOGIC
# -----------------------------
if clear_data:
    st.session_state.uploaded_files = []
    st.experimental_rerun()

# -----------------------------
# DIAGNOSIS
# -----------------------------
if run_diagnosis and st.session_state.uploaded_files and patient_name:

    slices = []
    images_for_display = []

    for file in st.session_state.uploaded_files:

        if not validate_image(file):
            st.error("Invalid image")
            st.stop()

        img = Image.open(file).convert("RGB")

        img_array = preprocess_image(img)

        slices.append(img_array)
        images_for_display.append(img)

    # 🔥 MODEL PREDICTION
    probs, final_index, real_confidence = predict_volume(model, slices)

    diagnosis = classes[final_index]

    # ✅ USE REAL CONFIDENCE (dynamic)
    # Option 1: Use model-returned confidence
    final_confidence = float(real_confidence)

    # Option 2 (safer fallback): use probability of predicted class
    if final_confidence is None or final_confidence == 0:
        final_confidence = float(probs[final_index])

    # -----------------------------
    # OUTPUT
    # -----------------------------
    st.subheader("AI Diagnostic Summary")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Predicted Condition", diagnosis)

    with col2:
        st.metric("Model Confidence", f"{final_confidence * 100:.2f}%")

    # -----------------------------
    # PROBABILITY CHART
    # -----------------------------
    st.subheader("Prediction Probability Distribution")

    prob_df = pd.DataFrame({
        "Condition": classes,
        "Probability": probs
    })

    st.bar_chart(prob_df.set_index("Condition"))

    # -----------------------------
    # IMAGES
    # -----------------------------
    st.subheader("MRI Images")

    for i in range(0, len(images_for_display), 4):
        row = st.columns(4)
        for j in range(4):
            if i + j < len(images_for_display):
                row[j].image(images_for_display[i + j], use_container_width=True)

    # -----------------------------
    # GRADCAM
    # -----------------------------
    st.subheader("Explainability Map")

    sample_img = preprocess_image(images_for_display[0])
    heatmap = generate_gradcam(model, sample_img)

    original = np.array(images_for_display[0].resize((128, 128)))
    overlay = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)

    st.image(overlay, use_container_width=True)

    # -----------------------------
    # REGION ANALYSIS
    # -----------------------------
    region_scores = analyze_brain_regions(heatmap)

    st.subheader("Brain Region Attention")

    region_df = pd.DataFrame(
        list(region_scores.items()),
        columns=["Region", "Attention"]
    )

    st.bar_chart(region_df.set_index("Region"))