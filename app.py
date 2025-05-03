
import streamlit as st
from PIL import Image
import matplotlib.pyplot as plt
from ultralytics import YOLO
import tempfile
import cv2
import os
import torch
import pandas as pd
import numpy as np

# === CONFIG ===
model_path = "runs/classify/train/weights/best.pt"
graph_folder = "runs/classify/train"
results_csv_path = "runs/classify/train/results.csv"
image_exts = [".png", ".jpg", ".jpeg"]

# === Load model once ===
@st.cache_resource
def load_model():
    return YOLO(model_path)

model = load_model()

# === SIDEBAR ===
st.sidebar.title("🧭 Navigation")
page = st.sidebar.radio("Go to", ["📊 Results & Training Outcomes", "🎥 Upload & Predict"])

# === HEADER ===
st.title("🧠 ASL Sign Classifier Dashboard")

# === PAGE 1: RESULTS ===
if page == "📊 Results & Training Outcomes":
    st.header("📈 Training Overview")

    if os.path.exists(results_csv_path):
        stats = pd.read_csv(results_csv_path)
        st.dataframe(stats)
    else:
        st.warning("⚠️ results.csv not found.")

    # Grid-style display of all other graphs
    st.subheader("🖼️ Full Training Graphs")
    if os.path.exists(graph_folder):
        graph_files = [f for f in os.listdir(graph_folder) if any(f.endswith(ext) for ext in image_exts)]
        cols = st.columns(3)
        for i, file in enumerate(graph_files):
            img_path = os.path.join(graph_folder, file)
            with cols[i % 3]:
                st.image(img_path, caption=file)
    else:
        st.warning(f"⚠️ Training folder not found at: {graph_folder}")

# === PAGE 2: PREDICTION ===
elif page == "🎥 Upload & Predict":
    st.header("🎥 Upload a Sign Video")

    uploaded_file = st.file_uploader("Upload a short ASL video", type=["mp4", "avi", "mov"])

    def extract_multiple_frames(video_path, num_frames=10):
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            return []
        frame_indices = [int(total_frames * p) for p in np.linspace(0.2, 0.8, num=num_frames)]
        frame_paths = []
        for i, idx in enumerate(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                temp_path = os.path.join(tempfile.gettempdir(), f"frame_{i}.jpg")
                cv2.imwrite(temp_path, frame)
                frame_paths.append(temp_path)
        cap.release()
        return frame_paths

    if uploaded_file:
        st.video(uploaded_file)
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())
        frame_paths = extract_multiple_frames(tfile.name)

        if frame_paths:
            st.markdown("🖼️ Extracted Frames:")
            cols = st.columns(len(frame_paths))
            for i, path in enumerate(frame_paths):
                with cols[i]:
                    st.image(path, caption=f"Frame {i+1}")

            # Predict and average probabilities
            probs = [model(path)[0].probs.data for path in frame_paths]
            avg_probs = torch.stack(probs).mean(dim=0)
            top1_idx = torch.argmax(avg_probs).item()
            top1_class = model.names[top1_idx]
            top1_conf = avg_probs[top1_idx].item()

            st.success(f"🔤 Predicted Sign: **{top1_class}** ({top1_conf*100:.2f}% confidence)")

            # Display Top-5 Predictions
            st.markdown("### 🔝 Top-5 Predictions:")
            top5 = torch.topk(avg_probs, k=5)
            for i in range(top5.indices.size(0)):
                class_name = model.names[top5.indices[i].item()]
                confidence = top5.values[i].item() * 100
                st.write(f"🔹 {class_name}: {confidence:.2f}%")
        else:
            st.error("❌ Failed to extract frames from video.")
