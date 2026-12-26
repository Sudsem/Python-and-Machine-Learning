# Convolutional Neural Networks (CNN) & Transfer Learning (VGG16) Projects

Bu proje, **4 farklı görüntü veri seti** (Grape, Date, Fruit & Veg, Rice) üzerinde hem sıfırdan eğitilmiş **CNN** hem de **Transfer Learning (VGG16)** yaklaşımları kullanılarak oluşturulmuş toplam **8 görüntü sınıflandırma modelini** ve canlı **Streamlit** web uygulamalarını içermektedir.

## Canlı Uygulamalar (Streamlit Community Cloud)

| Veri Seti | CNN (Sıfırdan) | Transfer Learning (VGG16) |
| :--- | :--- | :--- |
| **Rice (Pirinç)** | [Canlı Demo](https://python-and-machine-learning-qda8zudeq6iappc4zt5yids.streamlit.app) | [Canlı Demo](https://python-and-machine-learning-xzn8bc8fszptdiejsykzcb.streamlit.app) |
| **Fruit & Veg (Meyve/Sebze)** | [Canlı Demo](https://python-and-machine-learning-zmgk28iyctet3dt5oev4gd.streamlit.app) | [Canlı Demo](https://python-and-machine-learning-flcnh7t7jwstxqgjtm3abw.streamlit.app) |
| **Date (Hurma)** | [Canlı Demo](https://python-and-machine-learning-cmpcjgxufjy27no7drujwk.streamlit.app) | [Canlı Demo](https://python-and-machine-learning-ismxuebk2zewipyb92wwyn.streamlit.app) |
| **Grape (Üzüm Yaprağı)** | [Canlı Demo](https://python-and-machine-learning-p9fnbvmhtujnnfappxuiapp.streamlit.app) | [Canlı Demo](https://python-and-machine-learning-gqelwyjluayhkq4htp9ssg.streamlit.app) |

## Kullanılan Veri Setleri

1. **Grape Disease Detection Dataset:** Üzüm yaprağı hastalıklarının sınıflandırılması.
2. **Date Fruit Classification Dataset:** Kontrollü ortamda çekilmiş hurma türlerinin sınıflandırılması.
3. **Fruit and Vegetable Image Recognition:** Meyve ve sebze görsellerinin sınıflandırılması.
4. **Rice Image Dataset:** 5 farklı pirinç türünün (`Arborio`, `Basmati`, `Ipsala`, `Jasmine`, `Karacadag`) sınıflandırılması.

## Kurulum ve Çalıştırma

Herhangi bir uygulamayı yerel ortamda çalıştırmak için:

```bash
pip install -r requirements.txt
streamlit run dsbc-main/Odevler/CNN_(4project)/<proje_klasoru>/<model_klasoru>/app.py
