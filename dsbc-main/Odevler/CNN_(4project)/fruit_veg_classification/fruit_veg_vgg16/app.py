import  os
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(page_title="Meyve & Sebze Sınıflandırma (VGG16)", page_icon="🥦")

st.title("Meyve & Sebze Sınıflandırma (VGG16 Transfer Learning)")
st.write("VGG16Transfer Learning modeli ile 36 farklı meyve ve sebze türünü tahmin eder.")

CLASS_NAMES = [
    'Elma', 'Muz', 'Pancar', 'Dolmalık Biber', 'Lahana', 'Yeşil Biber (Capsicum)',
    'Havuç', 'Karnabahar', 'Acı Biber', 'Mısır', 'Salatalık', 'Patlıcan',
    'Sarımsak', 'Zencefil', 'Üzüm', 'Jalapeno Biberi', 'Kivi', 'Limon',
    'Marul', 'Mango', 'Soğan', 'Portakal', 'Kırmızı Biber (Paprika)', 'Armut',
    'Bezelye', 'Ananas', 'Nar', 'Patates', 'Turp', 'Soya Fasulyesi',
    'Ispanak', 'Şeker Mısır', 'Tatlı Patates', 'Domates', 'Şalgam', 'Karpuz'
]

@st.cache_resource
def load_model():
  base_dir = os.path.dirname(os.path.abspath(__file__))
  model_path = os.path.join(base_dir, "fruit_veg_tl_vgg16.keras")
  return tf.keras.models.load_model(model_path)

model = load_model()

uploaded_file = st.file_uploader("Bir meyve veya sebze görseli yükleyin...", type=["jpg", "jpeg", "png"])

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

    st.subheader("En Yüksek 3 Tahmin")
    top_3_indices = np.argsort(predictions[0])[-3:][::-1]
    for i in top_3_indices:
        st.write(f"- **{CLASS_NAMES[i]}**: %{predictions[0][i]*100:.2f}")