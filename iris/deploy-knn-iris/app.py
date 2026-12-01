
import streamlit as st
import joblib
import pandas as pd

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
@st.cache_resource
def load_model():
    return joblib.load("model_knn_iris.joblib")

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
        value=5.1,
        step=0.1
    )

    sepal_width = st.number_input(
        "Sepal Width (cm)",
        min_value=0.0,
        value=3.5,
        step=0.1
    )

with col2:
    petal_length = st.number_input(
        "Petal Length (cm)",
        min_value=0.0,
        value=1.4,
        step=0.1
    )

    petal_width = st.number_input(
        "Petal Width (cm)",
        min_value=0.0,
        value=0.2,
        step=0.1
    )

# ==============================
# PREDIKSI
# ==============================
if st.button("🔍 Prediksi Jenis Bunga", use_container_width=True):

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

    hasil = model.predict(data_input)

    st.success("Prediksi berhasil dilakukan!")

    st.subheader("Hasil Prediksi")

    st.markdown(f"## 🌺 {hasil[0]}")

    st.write("Data input yang digunakan:")

    st.dataframe(
        data_input,
        use_container_width=True,
        hide_index=True
    )

    # Probabilitas prediksi
    if hasattr(model, "predict_proba"):
        probabilitas = model.predict_proba(data_input)[0]

        nama_kelas = model.classes_

        hasil_probabilitas = pd.DataFrame({
            "Jenis Iris": nama_kelas,
            "Probabilitas": probabilitas
        })

        st.subheader("Probabilitas Setiap Kelas")

        st.bar_chart(
            hasil_probabilitas.set_index("Jenis Iris")
        )

        st.dataframe(
            hasil_probabilitas,
            use_container_width=True,
            hide_index=True
        )
