from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from src.predict import predict, INFO, CONF_THRESHOLD, CLASS_NAMES, pretty

ROOT = Path(__file__).parent
RES = ROOT / "results"
SAMPLES = sorted((ROOT / "sample_images").glob("*.*"))

st.set_page_config(page_title="Plant Leaf Disease Classifier", page_icon="🌿", layout="wide")
st.title("🌿 Plant Leaf Disease Classifier")
st.caption(f"Model: {INFO['model']} | Test accuracy {INFO['test_accuracy']:.3f} | "
           f"Test macro F1 {INFO['test_macro_f1']:.3f} | Educational project")

tab1, tab2, tab3, tab4 = st.tabs(["Predict", "Model Comparison", "Evaluation", "About"])

with tab1:
    source = st.radio("Image source", ["Upload a photo", "Use a sample image"], horizontal=True)
    image, note = None, None
    if source == "Upload a photo":
        up = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"])
        if up:
            image = Image.open(up)
    elif SAMPLES:
        choice = st.selectbox("Sample", SAMPLES, format_func=lambda p: pretty(p.stem))
        image = Image.open(choice)
        note = f"Sample file label: {pretty(choice.stem)}"
    else:
        st.info("No sample images found in sample_images/.")

    if image is not None:
        c1, c2 = st.columns(2)
        with c1:
            st.image(image, caption=note or "Your image", width="stretch")
        with c2:
            top, confident = predict(image)
            label, conf = top[0]
            if confident:
                st.success(f"Prediction: {label}  ({conf:.1%})")
            else:
                st.warning(f"Low confidence (below {CONF_THRESHOLD:.0%}). Best guess: {label} "
                           f"({conf:.1%}). Try a clearer photo of a single leaf.")
            if "healthy" in label.lower():
                st.write("No disease pattern detected for the supported classes.")
            else:
                st.write("A disease pattern was detected. Confirm with a local agricultural "
                         "expert before taking any action.")
            st.subheader("Top 3 predictions")
            for name, p in top:
                st.write(f"{name}: {p:.1%}")
                st.progress(min(max(p, 0.0), 1.0))
    st.caption("Supports 15 classes of pepper, potato and tomato leaves only. "
               "Trained on lab-style photos, so field photos may perform worse.")

with tab2:
    st.subheader("Validation comparison")
    st.dataframe(pd.read_csv(RES / "model_comparison.csv"), width="stretch")
    st.image(str(RES / "baseline_curves.png"), caption="Baseline CNN learning curves")
    st.image(str(RES / "transfer_curves.png"), caption="EfficientNetB0 learning curves (fine-tuning starts after epoch 8)")

with tab3:
    st.subheader("Held-out test results")
    st.dataframe(pd.read_csv(RES / "test_classification_report.csv", index_col=0), width="stretch")
    st.image(str(RES / "confusion_matrix.png"), caption="Confusion matrix (test set)")
    st.image(str(RES / "misclassified_examples.png"), caption="Misclassified test images")
    st.image(str(RES / "sample_predictions.png"), caption="Random test predictions")

with tab4:
    st.subheader("About")
    st.write("Dataset: PlantVillage (Kaggle, emmarex/plantdisease), 20,638 images, 15 classes.")
    st.write("Model: EfficientNetB0 with ImageNet pretrained weights (transfer learning), "
             "compared against a baseline CNN trained from scratch.")
    st.write(f"Low-confidence threshold: {CONF_THRESHOLD}, chosen on validation data.")
    st.write("Limitations: lab-style photos, near-duplicate images across splits are possible, "
             "15 classes only. Not agronomic advice.")
    st.write("Supported classes:")
    for c in CLASS_NAMES:
        st.write(f"- {pretty(c)}")