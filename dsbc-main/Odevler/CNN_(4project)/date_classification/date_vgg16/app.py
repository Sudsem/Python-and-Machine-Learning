import os
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

MODEL_PATH = "date_tl_vgg16.keras"
CLASS_NAMES = ['Ajwa', 'Galaxy', 'Medjool', 'Meneifi', 'Nabtat Ali', 'Rutab', 'Shaishe', 'Sokari', 'Sugaey']
IMG_SIZE = (128, 128)

@st.cache_resource
def load_model():
  base_dir = os.path.dirname(os.path.abspath(__file__))
  model_path = os.path.join(base_dir, "date_tl_vgg16.keras")
  return tf.keras.models.load_model(model_path)

st.title("Hurma Türü Sınıflandırma (Transfer Learning - VGG16)")
st.write("Sınıflandırmak istediğiniz hurma görselini yükleyin.")

uploaded_file = st.file_uploader("Bir görsel seçin...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Yüklenen Görsel", use_container_width=True)

    img = image.resize(IMG_SIZE)
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    model = load_model()
    preds = model.predict(img_array)[0]
    pred_class = CLASS_NAMES[np.argmax(preds)]
    confidence = np.max(preds) * 100

    st.success(f"**Tahmin:** {pred_class} (%{confidence:.2f})")
    st.bar_chart({CLASS_NAMES[i]: float(preds[i]) for i in range(len(CLASS_NAMES))})