# Fashion Deep Learning Recommendation System

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://python-and-machine-learning-aufpqj65qdjvjpeqmcnijn.streamlit.app/)

Bu proje, **ResNet50** (Transfer Learning / özellik çıkarımı) ve **NearestNeighbors** (`brute`, `euclidean`) algoritmaları kullanarak yüklenen bir moda ürünü fotoğrafına görsel olarak en benzer ürünleri öneren bir derin öğrenme uygulamasıdır.

## Canlı Uygulama
Uygulamayı doğrudan buradan deneyebilirsiniz: [Moda Öneri Sistemi (Streamlit)](https://python-and-machine-learning-aufpqj65qdjvjpeqmcnijn.streamlit.app/)

## Kullanılan Teknolojiler
- **Model:** ResNet50 (ImageNet ağırlıkları, GlobalMaxPool2D)
- **Benzerlik Arama:** Scikit-learn `NearestNeighbors(n_neighbors=6, algorithm='brute', metric='euclidean')`
- **Veri Seti:** Kaggle — Fashion Product Images (Small) (44.441 görsel)
- **Arayüz:** Streamlit

## Dosya Yapısı
- `app.py`: Streamlit web uygulaması
- `requirements.txt`: Gerekli Python kütüphaneleri
- `Images_features.pkl`: 44.441 ürüne ait normalize edilmiş 2048 boyutlu ResNet50 özellik vektörleri
- `filenames.pkl`: Görsel dosya yolları

## Kurulum ve Çalıştırma
```bash
pip install -r requirements.txt
streamlit run app.py
