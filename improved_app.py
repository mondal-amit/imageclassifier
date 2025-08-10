import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.preprocessing import image
import io

st.set_page_config(page_title="Cat vs Dog Classifier", page_icon="🐶🐱", layout="centered")

@st.cache_resource
def load_model(path='cat_dog_classifier.h5'):
    return tf.keras.models.load_model(path)

model = load_model('cat_dog_classifier.h5')

def preprocess_pil(pil_img, target_size=(150,150)):
    img = pil_img.convert("RGB").resize(target_size)
    arr = image.img_to_array(img) / 255.0
    return np.expand_dims(arr, axis=0)

def predict_image_bytes(img_bytes):
    pil_img = Image.open(io.BytesIO(img_bytes))
    x = preprocess_pil(pil_img)
    probs = model.predict(x)[0][0]
    label = "🐶 Dog" if probs > 0.5 else "🐱 Cat"
    return label, float(probs)

st.title("🐱 Cat vs 🐶 Dog Classifier")
st.write("Upload an image (jpg/png). The model will predict whether it's a cat or a dog.")

uploaded = st.file_uploader("Choose an image...", type=["jpg","jpeg","png"])
if uploaded is not None:
    try:
        bytes_data = uploaded.read()
        label, prob = predict_image_bytes(bytes_data)
        st.image(Image.open(io.BytesIO(bytes_data)), use_column_width=True)
        st.markdown(f"**Prediction:** {label}")
        st.info(f"Confidence: {prob:.3f}")
    except Exception as e:
        st.error(f"Error processing image: {e}")
