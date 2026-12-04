"""Streamlit app for Aerial Object Classification (Bird vs Drone) & YOLOv8 Detection."""

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

from src.config import CLASS_NAMES, IMG_SIZE, MODELS_DIR, REPORTS_DIR
from src.models import BackbonePreprocess

st.set_page_config(
    page_title="Aerial Object Classification & Detection",
    page_icon="🛸",
    layout="wide",
)


@st.cache_resource
def load_classifier(model_path: str) -> tf.keras.Model:
    """Load and cache a Keras classification model."""
    return tf.keras.models.load_model(
        model_path,
        custom_objects={"BackbonePreprocess": BackbonePreprocess},
    )


@st.cache_resource
def load_yolo_model(weights_path: str):
    """Load and cache an Ultralytics YOLOv8 model."""
    from ultralytics import YOLO

    return YOLO(weights_path)


def preprocess_for_classification(image: Image.Image) -> np.ndarray:
    """Resize RGB image to 224x224 and normalize pixel values to [0, 1]."""
    resized = image.convert("RGB").resize(IMG_SIZE)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def predict_classification(model: tf.keras.Model, image: Image.Image) -> Tuple[str, float, float]:
    """Return (predicted_label, confidence, drone_probability)."""
    batch = preprocess_for_classification(image)
    drone_prob = float(model.predict(batch, verbose=0)[0][0])
    bird_prob = 1.0 - drone_prob
    if drone_prob >= 0.5:
        return CLASS_NAMES[1].capitalize(), drone_prob, drone_prob
    return CLASS_NAMES[0].capitalize(), bird_prob, drone_prob


def main() -> None:
    st.title("Aerial Object Classification & Detection")
    st.markdown(
        "Classify aerial imagery as **Bird** or **Drone** using Deep Learning, "
        "and optionally localize objects with **YOLOv8**."
    )

    available_classifiers: List[Path] = sorted(MODELS_DIR.glob("*.keras"))
    yolo_path = MODELS_DIR / "best_yolov8.pt"

    with st.sidebar:
        st.header("Configuration")
        task_mode = st.radio(
            "Select Task",
            options=["Classification (Bird / Drone)", "Object Detection (YOLOv8)"],
        )

        selected_classifier = None
        conf_threshold = 0.25

        if task_mode.startswith("Classification"):
            if available_classifiers:
                default_idx = next(
                    (i for i, p in enumerate(available_classifiers) if p.name == "best_classifier.keras"),
                    0,
                )
                selected_classifier = st.selectbox(
                    "Classifier Model",
                    options=available_classifiers,
                    index=default_idx,
                    format_func=lambda p: p.name,
                )
            else:
                st.warning("No trained `.keras` models found in `models/`.")
        else:
            conf_threshold = st.slider("Confidence Threshold", 0.10, 0.90, 0.25, 0.05)
            if not yolo_path.is_file():
                st.warning("No `best_yolov8.pt` found in `models/`.")

        st.divider()
        st.caption("Domain: Aerial Surveillance, Wildlife Monitoring, Airspace Safety")

    uploaded_file = st.file_uploader(
        "Upload an aerial image", type=["jpg", "jpeg", "png", "webp"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Uploaded Image")
            st.image(image, use_container_width=True)

        with col2:
            if task_mode.startswith("Classification"):
                st.subheader("Classification Result")
                if selected_classifier is None:
                    st.error(
                        "Please train a classifier first by running:\n\n"
                        "`python -m src.train_classifier` and `python -m src.evaluate`"
                    )
                else:
                    model = load_classifier(str(selected_classifier))
                    label, confidence, drone_prob = predict_classification(model, image)
                    bird_prob = 1.0 - drone_prob

                    st.metric("Prediction", label, f"{confidence * 100:.2f}% confidence")
                    st.progress(confidence)
                    st.write(f"- **Bird probability:** {bird_prob * 100:.2f}%")
                    st.write(f"- **Drone probability:** {drone_prob * 100:.2f}%")
            else:
                st.subheader("YOLOv8 Detection Result")
                if not yolo_path.is_file():
                    st.error(
                        "Please train YOLOv8 first by running:\n\n"
                        "`python -m src.train_yolo`"
                    )
                else:
                    yolo_model = load_yolo_model(str(yolo_path))
                    results = yolo_model.predict(image, conf=conf_threshold, verbose=False)
                    result = results[0]

                    annotated_bgr = result.plot()
                    annotated_rgb = annotated_bgr[:, :, ::-1]
                    st.image(annotated_rgb, caption="Detected Objects", use_container_width=True)

                    boxes = result.boxes
                    if boxes is not None and len(boxes) > 0:
                        detections = []
                        for box in boxes:
                            cls_id = int(box.cls[0])
                            conf = float(box.conf[0])
                            cls_name = result.names.get(cls_id, str(cls_id)).capitalize()
                            detections.append({"Class": cls_name, "Confidence": round(conf, 4)})
                        det_df = pd.DataFrame(detections)
                        st.dataframe(det_df, use_container_width=True)
                    else:
                        st.info("No objects detected above the selected confidence threshold.")

    comparison_csv = REPORTS_DIR / "model_comparison.csv"
    if comparison_csv.is_file():
        with st.expander("View Model Comparison Report"):
            st.dataframe(pd.read_csv(comparison_csv), use_container_width=True)


if __name__ == "__main__":
    main()
