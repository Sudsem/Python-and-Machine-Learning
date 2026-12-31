import os
import pickle as pkl
import numpy as np
import streamlit as st
import tensorflow as tf
from numpy.linalg import norm
from PIL import Image
from sklearn.neighbors import NearestNeighbors
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.layers import GlobalMaxPool2D
from tensorflow.keras.preprocessing import image

from huggingface_hub import hf_hub_download

REPO_ID = "Nexa34/fashion-recommendation-data"

@st.cache_resource
def dosyalari_getir():
    features_path = hf_hub_download(repo_id=REPO_ID, filename="Images_features.pkl", repo_type="dataset")
    filenames_path = hf_hub_download(repo_id=REPO_ID, filename="filenames.pkl", repo_type="dataset")
    return features_path, filenames_path

features_path, filenames_path = dosyalari_getir()
Image_features = pkl.load(open(features_path, 'rb'))
filenames = pkl.load(open(filenames_path, 'rb'))

st.set_page_config(page_title="Moda Öneri Sistemi", layout="wide")
st.title("Fashion Deep Learning Recommendation System")
st.write("Bir ürün fotoğrafı yükleyin,benzer ürünler önerilsin.")

@st.cache_resource
def model_ve_veri_yukle():
    base_model = ResNet50(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False
    model = tf.keras.models.Sequential([
        base_model,
        GlobalMaxPool2D()
    ])

    image_features = np.array(pkl.load(open("Images_features.pkl", "rb")))
    filenames = pkl.load(open("filenames.pkl", "rb"))

    n_komsu = min(6, len(image_features))
    neighbors = NearestNeighbors(n_neighbors=n_komsu, algorithm="brute", metric="euclidean")
    neighbors.fit(image_features)

    return model, neighbors, filenames

def ozellik_cikar(img_pil, model):
    img_resized = img_pil.convert("RGB").resize((224, 224))
    img_array = image.img_to_array(img_resized)
    img_expand = np.expand_dims(img_array, axis=0)
    img_preprocess = preprocess_input(img_expand)
    sonuc = model.predict(img_preprocess, verbose=0).flatten()
    return sonuc / norm(sonuc)

model, neighbors, filenames = model_ve_veri_yukle()

yuklenen_dosya = st.file_uploader("Bir kıyafet / ürün fotoğrafı yükleyin", type=["jpg", "jpeg", "png"])

if yuklenen_dosya is not None:
    secilen_resim = Image.open(yuklenen_dosya)
    st.subheader("Seçtiğiniz Ürün")
    st.image(secilen_resim, width=250)

    with st.spinner("Benzer ürünler aranıyor..."):
        ozellik = ozellik_cikar(secilen_resim, model)
        distances, indices = neighbors.kneighbors([ozellik])

    st.subheader("Benzer Önerilen Ürünler")
    oneriler = indices[0][1:] if len(indices[0]) > 1 else indices[0]
    sutunlar = st.columns(len(oneriler))

    for sutun, idx in zip(sutunlar, oneriler):
        with sutun:
            resim_yolu = filenames[idx]
            if os.path.exists(resim_yolu):
                st.image(resim_yolu, use_container_width=True)
            else:
                st.caption(f"Dosya bulunamadı:\n{resim_yolu}")