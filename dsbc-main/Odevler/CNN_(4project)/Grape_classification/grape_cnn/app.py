import os
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(page_title="Üzüm Yaprağı Hastalık Tespiti (CNN)", page_icon="🍇")

st.title("Üzüm Yaprağı Hastalık Tespiti (CNN)")
st.write("Sıfırdan eğitilmiş CNN modeli ile üzüm yaprağı görüntülerini sınıflandırır.")

CLASS_NAMES = [
    'Black Rot (Siyah Çürüklük)',
    'ESCA (Kav Hastalığı)',
    'Healthy (Sağlıklı)',
    'Leaf Blight (Yaprak Yanıklığı)'
]

@st.cache_resource
def load_model():
  base_dir = os.path.dirname(os.path.abspath(__file__))
  model_path = os.path.join(base_dir, "grape_cnn_model.keras")
  return tf.keras.models.load_model(model_path)

model = load_model()

uploaded_file = st.file_uploader("Bir üzüm yaprağı görseli yükleyin...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Yüklenen Görsel", use_container_width=True)

    img = image.resize((128, 128))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    with st.spinner("Tahmin ediliyor..."):
        predictions = model.predict(img_array)
        pred_index = np.argmax(predictions[0])
        confidence = float(np.max(predictions[0])) * 100

    st.success(f"**Tahmin:** {CLASS_NAMES[pred_index]}")
    st.info(f"**Güven Oranı:** %{confidence:.2f}")

    st.subheader("Tüm Sınıf Olasılıkları")
    for i, name in enumerate(CLASS_NAMES):
        st.write(f"- **{name}**: %{predictions[0][i]*100:.2f}")
