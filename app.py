import os
import json
import time
from datetime import datetime
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image
import tensorflow as tf

st.set_page_config(
    page_title="SceneCast AI — Face Segmentation",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = os.path.join("models", "best_unet_model.keras")
META_PATH = os.path.join("models", "best_model_metadata.json")
COMP_PATH = os.path.join("models", "model_comparison.csv")
EDA_SUMMARY_PATH = os.path.join("eda_plots", "eda_summary.json")
PLOT_DIR = "eda_plots"
IMG_SIZE = 256


# ---------------- CUSTOM OBJECTS FOR MODEL LOADING ----------------
@tf.keras.utils.register_keras_serializable(package="SceneCast")
def dice_coef(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.reshape(tf.cast(y_true, tf.float32), [-1])
    y_pred_f = tf.reshape(tf.cast(y_pred, tf.float32), [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)


@tf.keras.utils.register_keras_serializable(package="SceneCast")
def iou_metric(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.reshape(tf.cast(y_true, tf.float32), [-1])
    y_pred_b = tf.cast(tf.reshape(y_pred, [-1]) > 0.5, tf.float32)
    intersection = tf.reduce_sum(y_true_f * y_pred_b)
    union = tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_b) - intersection
    return (intersection + smooth) / (union + smooth)


@tf.keras.utils.register_keras_serializable(package="SceneCast")
def dice_loss(y_true, y_pred):
    return 1.0 - dice_coef(y_true, y_pred)


@tf.keras.utils.register_keras_serializable(package="SceneCast")
def bce_dice_loss(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return tf.reduce_mean(bce) + dice_loss(y_true, y_pred)


@st.cache_resource
def load_segmentation_model():
    if not os.path.exists(MODEL_PATH):
        return None
    custom_objs = {
        "dice_coef": dice_coef,
        "iou_metric": iou_metric,
        "dice_loss": dice_loss,
        "bce_dice_loss": bce_dice_loss,
    }
    return tf.keras.models.load_model(MODEL_PATH, custom_objects=custom_objs)


@st.cache_data
def load_json_file(path):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@st.cache_data
def load_comparison_df():
    if os.path.exists(COMP_PATH):
        return pd.read_csv(COMP_PATH)
    return pd.DataFrame()


def run_face_segmentation(model, pil_image, threshold=0.5, min_area_ratio=0.002):
    orig_rgb = np.asarray(pil_image.convert("RGB"), dtype=np.uint8)
    orig_h, orig_w = orig_rgb.shape[:2]

    resized = cv2.resize(orig_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    inp = np.expand_dims(resized.astype(np.float32), axis=0)

    t0 = time.perf_counter()
    pred_prob = model(inp, training=False).numpy()[0, :, :, 0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    prob_full = cv2.resize(pred_prob, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    mask_bin = (prob_full >= threshold).astype(np.uint8)

    # Create green mask overlay
    green = np.zeros_like(orig_rgb)
    green[:, :, 1] = 255
    overlay = np.where(mask_bin[..., None] == 1, (0.62 * orig_rgb + 0.38 * green).astype(np.uint8), orig_rgb)

    # Extract face regions & bounding boxes
    contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = orig_h * orig_w * min_area_ratio
    boxed_img = overlay.copy()
    detected_faces = []

    face_idx = 0
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        face_idx += 1
        x, y, w, h = cv2.boundingRect(cnt)
        region_probs = prob_full[y : y + h, x : x + w]
        region_mask = mask_bin[y : y + h, x : x + w]
        conf = float(region_probs[region_mask == 1].mean() * 100.0) if np.any(region_mask == 1) else 0.0

        cv2.rectangle(boxed_img, (x, y), (x + w, y + h), (0, 255, 128), 2)
        label = f"Cast #{face_idx} ({conf:.1f}%)"
        text_y = max(y - 8, 18)
        cv2.putText(boxed_img, label, (x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 128), 2)

        detected_faces.append(
            {
                "Cast_Slot": f"Cast #{face_idx}",
                "BBox_X": int(x),
                "BBox_Y": int(y),
                "Width_px": int(w),
                "Height_px": int(h),
                "Confidence_%": round(conf, 2),
            }
        )

    avg_conf = float(prob_full[mask_bin == 1].mean() * 100.0) if np.any(mask_bin == 1) else 0.0
    coverage_pct = float(mask_bin.mean() * 100.0)

    return {
        "mask_visual": (mask_bin * 255).astype(np.uint8),
        "overlay_boxed": boxed_img,
        "faces": detected_faces,
        "face_count": len(detected_faces),
        "avg_confidence": round(avg_conf, 2),
        "coverage_pct": round(coverage_pct, 2),
        "inference_ms": round(elapsed_ms, 2),
    }


model = load_segmentation_model()
meta = load_json_file(META_PATH)
eda_summary = load_json_file(EDA_SUMMARY_PATH)
comp_df = load_comparison_df()

if "detection_logs" not in st.session_state:
    st.session_state["detection_logs"] = []

# ---------------- SIDEBAR NAVIGATION ----------------
st.sidebar.markdown("## 🎬 SceneCast AI")
st.sidebar.caption("Real-Time Face Segmentation & Cast Identification")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigate to:",
    [
        "📊 Overview & KPIs",
        "🎭 Live Face Segmentation",
        "🖼️ EDA Visual Insights",
        "📈 Model Evaluation & Metrics",
        "👤 About Creator",
    ],
)

st.sidebar.divider()
if meta:
    st.sidebar.success(
        f"**Active Model:** {meta.get('best_model_name', 'N/A')}\n\n"
        f"**Val Dice:** {meta.get('dice_coefficient', 0):.4f}\n\n"
        f"**Model Size:** {meta.get('model_size_mb', 0)} MB"
    )

# ---------------- PAGE 1: OVERVIEW & KPIs ----------------
if page == "📊 Overview & KPIs":
    st.title("SceneCast AI — Real-Time Face Segmentation")
    st.markdown(
        "An end-to-end Computer Vision and Deep Learning dashboard built with **Python, TensorFlow/Keras, "
        "MobileNetV2 U-Net, OpenCV, Plotly, and Streamlit** to segment actor faces in movie scenes for "
        "pause-and-identify streaming experiences."
    )
    st.divider()

    total_imgs = eda_summary.get("total_images", 0)
    total_faces = eda_summary.get("total_faces_annotated", 0)
    val_dice = meta.get("dice_coefficient", 0.0)
    inf_ms = meta.get("inference_ms", 0.0)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Movie Scene Images", f"{int(total_imgs):,}")
    k2.metric("Annotated Faces", f"{int(total_faces):,}")
    k3.metric("Best Validation Dice", f"{val_dice:.4f}")
    k4.metric("Avg Inference Speed", f"{inf_ms:.1f} ms")

    st.divider()

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Model Performance Comparison (Dice & IoU)")
        if not comp_df.empty:
            fig_bar = px.bar(
                comp_df,
                x="Model",
                y="Dice",
                color="Dice",
                color_continuous_scale="Blues",
                text="Dice",
                labels={"Dice": "Validation Dice Coefficient"},
            )
            fig_bar.update_traces(texttemplate="%{text:.3f}", textposition="outside")
            fig_bar.update_layout(height=400, yaxis_range=[0, 1.05], margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_bar, use_container_width=True)

    with col_right:
        st.subheader("Faces per Movie Scene Distribution")
        faces_dist = eda_summary.get("faces_distribution", {})
        if faces_dist:
            dist_df = pd.DataFrame(
                [{"Faces_in_Scene": f"{k} Face(s)", "Scenes": v} for k, v in faces_dist.items()]
            )
            fig_donut = px.pie(
                dist_df,
                names="Faces_in_Scene",
                values="Scenes",
                hole=0.45,
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            fig_donut.update_traces(textposition="inside", textinfo="percent")
            fig_donut.update_layout(height=400, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_donut, use_container_width=True)

    st.divider()
    st.subheader("Project Pipeline & Deliverables Summary")
    summary_rows = pd.DataFrame(
        [
            {
                "Component": "Preprocessed Scene Dataset",
                "Description": "Resized 256x256 movie scenes paired with binary face segmentation masks & augmentations",
                "Details": f"{int(total_imgs)} scenes | {int(total_faces)} faces | Avg {eda_summary.get('avg_face_coverage_pct', 0)}% mask area",
            },
            {
                "Component": "Segmentation Architecture",
                "Description": "Transfer Learning MobileNetV2 Encoder + U-Net Decoder with Skip Connections & Custom Dice Loss",
                "Details": f"Winner: {meta.get('best_model_name', 'N/A')} (F1: {meta.get('f1_score', 0):.4f}, IoU: {meta.get('iou', 0):.4f})",
            },
            {
                "Component": "Saved Model Weights",
                "Description": "Serialized Keras model & H5 weights ready for local and cloud deployment",
                "Details": f"models/best_unet_model.keras ({meta.get('model_size_mb', 0)} MB)",
            },
        ]
    )
    st.dataframe(summary_rows, use_container_width=True, hide_index=True)

# ---------------- PAGE 2: LIVE FACE SEGMENTATION ----------------
elif page == "🎭 Live Face Segmentation":
    st.title("Real-Time Face Segmentation & Cast Overlay")
    st.markdown("Upload a movie scene screenshot or capture a frame from your webcam to segment faces and export logs.")

    if model is None:
        st.error("Trained model not found at `models/best_unet_model.keras`. Please run `python src\\train_models.py` first.")
    else:
        c_set1, c_set2 = st.columns(2)
        with c_set1:
            input_mode = st.radio("Select Input Source:", ["Upload Movie Scene Image", "Real-Time Webcam Capture"], horizontal=True)
        with c_set2:
            threshold = st.slider("Mask Confidence Threshold", min_value=0.20, max_value=0.85, value=0.45, step=0.05)

        img_source = None
        source_name = ""

        if input_mode == "Upload Movie Scene Image":
            uploaded = st.file_uploader("Upload an image (JPG, JPEG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"])
            if uploaded is not None:
                img_source = Image.open(uploaded)
                source_name = uploaded.name
        else:
            cam_photo = st.camera_input("Capture a frame from your webcam")
            if cam_photo is not None:
                img_source = Image.open(cam_photo)
                source_name = f"webcam_{datetime.now().strftime('%H%M%S')}.jpg"

        if img_source is not None:
            res = run_face_segmentation(model, img_source, threshold=threshold)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Detected Cast Faces", f"{res['face_count']}")
            m2.metric("Processing Time", f"{res['inference_ms']:.1f} ms")
            m3.metric("Avg Mask Confidence", f"{res['avg_confidence']:.1f}%")
            m4.metric("Face Area Coverage", f"{res['coverage_pct']:.2f}%")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.image(img_source, caption="Original Input Scene", use_container_width=True)
            with col2:
                st.image(res["mask_visual"], caption="Predicted Binary Face Mask", use_container_width=True)
            with col3:
                st.image(res["overlay_boxed"], caption="Segmented Mask + Cast Bounding Boxes", use_container_width=True)

            if res["faces"]:
                st.subheader("Detected Cast Regions")
                st.dataframe(pd.DataFrame(res["faces"]), use_container_width=True, hide_index=True)

            # Record log entry
            log_entry = {
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Source": source_name,
                "Threshold": threshold,
                "Faces_Detected": res["face_count"],
                "Avg_Confidence_%": res["avg_confidence"],
                "Face_Area_%": res["coverage_pct"],
                "Inference_ms": res["inference_ms"],
            }
            if not st.session_state["detection_logs"] or st.session_state["detection_logs"][-1]["Source"] != source_name or st.session_state["detection_logs"][-1]["Threshold"] != threshold:
                st.session_state["detection_logs"].append(log_entry)

        if st.session_state["detection_logs"]:
            st.divider()
            st.subheader("Detection Logs & Export")
            logs_df = pd.DataFrame(st.session_state["detection_logs"])
            st.dataframe(logs_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Download Detection Logs (CSV)",
                data=logs_df.to_csv(index=False).encode("utf-8"),
                file_name="scenecast_detection_logs.csv",
                mime="text/csv",
            )

# ---------------- PAGE 3: EDA VISUAL INSIGHTS ----------------
elif page == "🖼️ EDA Visual Insights":
    st.title("Exploratory Data Analysis (EDA)")
    st.markdown("Visual inspection of movie scene images, binary face masks, face count distribution, and image dimensions.")

    plots = [
        ("1. Sample Movie Scenes, Binary Face Masks & Overlays", os.path.join(PLOT_DIR, "01_sample_images_and_masks.png")),
        ("2. Distribution of Faces per Movie Scene", os.path.join(PLOT_DIR, "02_faces_per_image.png")),
        ("3. Face Mask Pixel Coverage (%) Across Dataset", os.path.join(PLOT_DIR, "03_mask_coverage.png")),
        ("4. Original Movie Scene Image Dimensions", os.path.join(PLOT_DIR, "04_image_dimensions.png")),
    ]

    for title, path in plots:
        st.subheader(title)
        if os.path.exists(path):
            st.image(path, use_container_width=True)
        else:
            st.warning(f"Chart not found at `{path}`. Run `python src\\eda.py` to generate it.")
        st.divider()

# ---------------- PAGE 4: MODEL EVALUATION & METRICS ----------------
elif page == "📈 Model Evaluation & Metrics":
    st.title("Performance Dashboard & Hyperparameter Experiments")
    st.markdown("Comparison across Baseline U-Net, MobileNetV2 U-Net (Frozen Encoder), and Fine-Tuned MobileNetV2 U-Net.")

    if not comp_df.empty:
        st.subheader("Model & Hyperparameter Comparison Table")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Dice, IoU & F1-Score Comparison")
        p5 = os.path.join(PLOT_DIR, "05_model_comparison.png")
        if os.path.exists(p5):
            st.image(p5, use_container_width=True)
    with c2:
        st.subheader("Validation Dice Across Epochs")
        p7 = os.path.join(PLOT_DIR, "07_training_history.png")
        if os.path.exists(p7):
            st.image(p7, use_container_width=True)

    st.divider()
    st.subheader("Validation Set Sample Predictions (Ground Truth vs Predicted Mask)")
    p6 = os.path.join(PLOT_DIR, "06_sample_predictions.png")
    if os.path.exists(p6):
        st.image(p6, use_container_width=True)

# ---------------- PAGE 5: ABOUT CREATOR ----------------
elif page == "👤 About Creator":
    st.title("About Creator")
    st.markdown(
        """
### Shubham Jaswal
**SceneCast AI — Real-Time Face Segmentation for Movie Cast Identification (Capstone Project)**

#### Project Highlights
- **Data Pipeline & EDA:** Processed 409 movie scene images and binary face masks (`256x256`) with synchronized flip, crop, and lighting augmentations.
- **Model Architecture:** Built and benchmarked **Baseline U-Net** vs **MobileNetV2-Encoder U-Net** with skip connections and **Custom BCE + Dice Loss**.
- **Fine-Tuning & Tracking:** Implemented checkpointing (`.h5` weights), EarlyStopping, ReduceLROnPlateau, and tracked Dice Coefficient, IoU, F1-Score, and inference latency.
- **Deployment:** Interactive Streamlit dashboard supporting movie screenshot uploads, live webcam capture, cast bounding-box overlays, and downloadable CSV detection logs.
        """
    )
