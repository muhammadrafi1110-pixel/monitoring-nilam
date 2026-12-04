import os
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(page_title="Deteksi Kesehatan Nilam Aceh", page_icon="🌿", layout="centered")

MODEL_PATH = "model_nilam_cnn.keras"
IMG_SIZE = (224, 224)
CLASS_SAKIT, CLASS_SEHAT = "Nilam Sakit", "Nilam Sehat"   # output model: 1 = sehat, 0 = sakit


@st.cache_resource(show_spinner="Memuat model...")
def muat_model():
    import tensorflow as tf
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def prediksi(model, img: Image.Image) -> float:
    """Mengembalikan peluang nilam SEHAT (0-1)."""
    img = ImageOps.exif_transpose(img).convert("RGB").resize(IMG_SIZE)
    arr = np.expand_dims(np.asarray(img, dtype="float32"), 0)   # skala 0-255, preprocessing ada di dalam model
    return float(model.predict(arr, verbose=0)[0][0])


st.title("🌿 Deteksi Kesehatan Tanaman Nilam Aceh")
st.write("Upload atau foto daun/tanaman nilam, lalu model CNN akan menentukan apakah **sehat** atau **sakit**.")

if not os.path.exists(MODEL_PATH):
    st.error(f"File model `{MODEL_PATH}` tidak ditemukan. Letakkan di folder yang sama dengan app.py.")
    st.stop()

model = muat_model()

sumber = st.radio("Sumber gambar", ["Upload file", "Kamera"], horizontal=True)
if sumber == "Upload file":
    file = st.file_uploader("Pilih foto", type=["jpg", "jpeg", "png", "webp"])
else:
    file = st.camera_input("Ambil foto")

if file is not None:
    img = Image.open(file)
    st.image(img, caption="Gambar yang dianalisis", use_container_width=True)

    with st.spinner("Menganalisis..."):
        p_sehat = prediksi(model, img)
    p_sakit = 1 - p_sehat
    sehat = p_sehat >= 0.5
    yakin = max(p_sehat, p_sakit) * 100

    if sehat:
        st.success(f"✅ {CLASS_SEHAT} (keyakinan {yakin:.1f}%)")
    else:
        st.error(f"⚠️ {CLASS_SAKIT} (keyakinan {yakin:.1f}%)")
    if yakin < 70:
        st.warning("Keyakinan model rendah. Coba foto ulang dengan cahaya yang cukup dan daun terlihat jelas.")

    c1, c2 = st.columns(2)
    c1.metric(CLASS_SEHAT, f"{p_sehat*100:.1f}%")
    c2.metric(CLASS_SAKIT, f"{p_sakit*100:.1f}%")
    st.progress(p_sehat, text="Peluang sehat")

st.caption("Hasil bersifat prediksi model dan bukan diagnosis pasti. Konsultasikan dengan penyuluh pertanian untuk penanganan.")
