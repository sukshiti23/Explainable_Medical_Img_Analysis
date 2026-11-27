"""Interactive Streamlit demonstration for explainable ChestX-ray14 predictions."""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import streamlit as st
from PIL import Image

from app.inference import load_model, predict_pil
from utils.helpers import load_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "config.yaml"
st.set_page_config(page_title="Chest X-ray Explainable AI", page_icon="🩻", layout="wide")


@st.cache_resource(show_spinner="Loading the DenseNet121 model…")
def get_model(path: str):
    return load_model(path)


def main() -> None:
    """Render upload, inference, confidence chart, and Grad-CAM views."""
    config = load_config(CONFIG_PATH)
    labels = config["data"]["labels"]
    app_config = config["app"]
    st.title("Explainable Chest X-ray Analysis")
    st.caption("DenseNet121 multi-label predictions with Grad-CAM visual explanations")
    st.warning("Research and educational prototype only. It is not a medical device and must not be used for diagnosis or treatment decisions.")
    uploaded = st.file_uploader("Upload a frontal chest X-ray", type=["png", "jpg", "jpeg"])
    model_path = ROOT / app_config["model_path"]
    if not model_path.is_file():
        st.info(f"Model checkpoint not found at `{model_path}`. Train the model first (see README).")
        return
    if uploaded is None:
        st.markdown("Upload a PNG or JPEG image to view predictions and explanations.")
        return
    image = Image.open(uploaded).convert("RGB")
    left, right = st.columns(2)
    with left:
        st.subheader("Uploaded image"); st.image(image, use_container_width=True)
    try:
        model = get_model(str(model_path))
        with st.spinner("Analyzing image…"):
            probabilities, _, _ = predict_pil(model, image, config["data"]["image_size"])
        scores = pd.DataFrame({"Disease": labels, "Probability": probabilities})
        scores = scores.sort_values("Probability", ascending=False).reset_index(drop=True)
        threshold = float(app_config["threshold"])
        predicted = scores[scores["Probability"] >= threshold]
        with right:
            st.subheader("Predicted abnormalities")
            if predicted.empty:
                st.write(f"No label reached the configured threshold ({threshold:.2f}).")
            else:
                for row in predicted.itertuples(index=False):
                    st.write(f"**{row.Disease.replace('_', ' ')}** — {row.Probability:.1%}")
            st.subheader("Class confidence scores")
            chart = scores.set_index("Disease")
            st.bar_chart(chart)
        class_name = st.selectbox("Choose a class for Grad-CAM", labels,
                                  index=int(probabilities.argmax()))
        class_index = labels.index(class_name)
        with st.spinner("Generating Grad-CAM…"):
            _, heatmap, overlay = predict_pil(model, image, config["data"]["image_size"], class_index)
        xai_left, xai_right = st.columns(2)
        with xai_left:
            st.subheader(f"Grad-CAM: {class_name.replace('_', ' ')}")
            st.image(overlay, caption="Highlighted regions are model attribution, not a lesion segmentation.", use_container_width=True)
        with xai_right:
            st.subheader("Heatmap"); st.image(heatmap, clamp=True, use_container_width=True)
        report = {"model": "DenseNet121 / NIH ChestX-ray14", "threshold": threshold,
                  "predictions": {label: float(probabilities[i]) for i, label in enumerate(labels)}}
        st.download_button("Download prediction report (JSON)", json.dumps(report, indent=2),
                           file_name="chest_xray_prediction.json", mime="application/json")
    except Exception as exc:
        st.error(f"Inference failed: {exc}")


if __name__ == "__main__":
    main()
