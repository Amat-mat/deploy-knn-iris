
import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

# ==============================
# KONFIGURASI APLIKASI
# ==============================

st.set_page_config(
    page_title="KNN Iris Classification",
    page_icon="🌸",
    layout="centered"
)

# ==============================
# LOAD MODEL
# ==============================

# Mengambil lokasi folder app.py
BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_model():
    model_path = BASE_DIR / "model_knn_iris.joblib"

    # Memeriksa keberadaan file model
    if not model_path.exists():
        st.error(
            f"File model tidak ditemukan: {model_path}"
        )
        st.stop()

    # Memuat model KNN
    return joblib.load(model_path)

model = load_model()

# ==============================
# HEADER
# ==============================

st.title("🌸 Iris Flower Classification")

st.write(
    "Aplikasi klasifikasi bunga Iris menggunakan "
    "algoritma K-Nearest Neighbors (KNN)."
)

st.divider()

# ==============================
# INPUT DATA
# ==============================

st.subheader("Input Karakteristik Bunga")

col1, col2 = st.columns(2)

with col1:
    sepal_length = st.number_input(
        "Sepal Length (cm)",
        min_value=0.0,
        max_value=10.0,
        value=5.1,
        step=0.1,
        format="%.1f"
    )

    sepal_width = st.number_input(
        "Sepal Width (cm)",
        min_value=0.0,
        max_value=10.0,
        value=3.5,
        step=0.1,
        format="%.1f"
    )

with col2:
    petal_length = st.number_input(
        "Petal Length (cm)",
        min_value=0.0,
        max_value=10.0,
        value=1.4,
        step=0.1,
        format="%.1f"
    )

    petal_width = st.number_input(
        "Petal Width (cm)",
        min_value=0.0,
        max_value=10.0,
        value=0.2,
        step=0.1,
        format="%.1f"
    )

st.divider()

# ==============================
# PREDIKSI
# ==============================

if st.button(
    "🔍 Prediksi Jenis Bunga",
    use_container_width=True
):

    # Membuat DataFrame dari input pengguna
    data_input = pd.DataFrame(
        [[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]],
        columns=[
            "SepalLengthCm",
            "SepalWidthCm",
            "PetalLengthCm",
            "PetalWidthCm"
        ]
    )

    # Melakukan prediksi
    hasil = model.predict(data_input)

    # ==============================
    # HASIL PREDIKSI
    # ==============================

    st.success("Prediksi berhasil dilakukan!")

    st.subheader("Hasil Prediksi")

    st.markdown(f"## 🌺 {hasil[0]}")

    # ==============================
    # DATA INPUT
    # ==============================

    st.write("Data input yang digunakan:")

    st.dataframe(
        data_input,
        use_container_width=True,
        hide_index=True
    )

    # ==============================
    # PROBABILITAS PREDIKSI
    # ==============================

    if hasattr(model, "predict_proba"):

        probabilitas = model.predict_proba(data_input)[0]

        nama_kelas = model.classes_

        hasil_probabilitas = pd.DataFrame({
            "Jenis Iris": nama_kelas,
            "Probabilitas": probabilitas
        })

        hasil_probabilitas["Persentase"] = (
            hasil_probabilitas["Probabilitas"] * 100
        )

        st.subheader("Probabilitas Setiap Kelas")

        # Grafik probabilitas
        st.bar_chart(
            hasil_probabilitas.set_index("Jenis Iris")[
                "Persentase"
            ]
        )

        # Tabel probabilitas
        st.dataframe(
            hasil_probabilitas[
                ["Jenis Iris", "Persentase"]
            ].style.format({
                "Persentase": "{:.2f}%"
            }),
            use_container_width=True,
            hide_index=True
        )

# ==============================
# FOOTER
# ==============================

st.divider()

st.caption(
    "Metode: K-Nearest Neighbors (KNN) | Dataset: Iris"
)

st.caption(
    "Dibuat menggunakan Python dan Streamlit."
)
