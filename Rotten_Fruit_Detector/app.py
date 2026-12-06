import os
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(page_title="AI Rotten Fruit Detection System", layout="wide")

st.title("AI-Based Rotten Fruit Detection System")
st.write("Upload one or multiple fruit images to classify them as Fresh or Rotten and view total counts.")

if not os.path.exists("fruit_model.h5"):
    st.error("Model file 'fruit_model.h5' not found! Please add images to dataset/fresh and dataset/rotten, then run 'python train.py'.")
    st.stop()

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("fruit_model.h5")

model = load_model()

uploaded_files = st.file_uploader(
    "Upload Fruit Images (JPG, JPEG, PNG)",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

if uploaded_files:
    fresh_count = 0
    rotten_count = 0

    cols = st.columns(3)
    for idx, file in enumerate(uploaded_files):
        img = Image.open(file).convert("RGB")
        resized = img.resize((128, 128))
        arr = np.expand_dims(np.array(resized), axis=0)

        pred = model.predict(arr, verbose=0)[0][0]

        with cols[idx % 3]:
            st.image(img, caption=file.name, use_container_width=True)
            if pred >= 0.5:
                rotten_count += 1
                conf = pred * 100
                st.error(f"ROTTEN ({conf:.1f}% Confidence)")
            else:
                fresh_count += 1
                conf = (1 - pred) * 100
                st.success(f"FRESH ({conf:.1f}% Confidence)")

    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Fruits Checked", len(uploaded_files))
    c2.metric("Fresh Fruits", fresh_count)
    c3.metric("Rotten Fruits", rotten_count)
