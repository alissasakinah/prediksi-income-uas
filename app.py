import joblib
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

# ================= CONFIG =================
st.set_page_config(
    page_title="Income Prediction",
    page_icon="💼",
    layout="wide"
)

# ================= STYLE =================
st.markdown("""
<style>
.stApp {
    background: #f5f7fb;
}

.main .block-container {
    max-width: 1180px;
    padding: 1rem 1.5rem 2rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

.hero {
    background: linear-gradient(110deg, #142c4d, #2469a5);
    padding: 22px 30px;
    border-radius: 15px;
    color: white;
    margin-bottom: 18px;
}

.hero h1 {
    color: white;
    font-size: 27px;
    margin: 0 0 7px 0;
}

.hero p {
    color: #e1edfa;
    font-size: 13px;
    margin: 0;
}

.section-title {
    font-size: 20px;
    font-weight: 750;
    color: #193453;
    margin: 12px 0 2px;
}

.section-desc {
    color: #75849a;
    font-size: 12px;
    margin-bottom: 12px;
}

.card-title {
    background: white;
    padding: 12px 14px;
    border: 1px solid #e1e8f0;
    border-radius: 10px;
    color: #1c4269;
    font-weight: 700;
    font-size: 14px;
    margin-bottom: 10px;
}

div[data-testid="stVerticalBlock"] {
    gap: 0.45rem;
}

div[data-testid="stWidgetLabel"] p {
    font-size: 12px;
    font-weight: 600;
    color: #34465e;
}

div[data-baseweb="select"] > div {
    border-radius: 8px;
}

div[data-testid="stNumberInput"] input {
    border-radius: 8px;
}

div[data-testid="stFormSubmitButton"] button {
    background: #1769ad;
    color: white;
    border: none;
    border-radius: 9px;
    height: 46px;
    font-weight: 700;
    font-size: 14px;
}

div[data-testid="stFormSubmitButton"] button:hover {
    background: #104c80;
    color: white;
}

.result-card {
    background: linear-gradient(120deg, #142c4d, #2469a5);
    color: white;
    padding: 22px;
    border-radius: 14px;
    text-align: center;
    margin: 12px 0;
}

.result-card h2 {
    color: white;
    margin: 7px 0;
    font-size: 27px;
}

.result-card p {
    color: #e1edfa;
    font-size: 13px;
}

.metric {
    background: white;
    border: 1px solid #e1e8f0;
    border-radius: 10px;
    padding: 14px;
    margin-bottom: 8px;
}

.metric-label {
    color: #75849a;
    font-size: 12px;
}

.metric-value {
    color: #193453;
    font-size: 22px;
    font-weight: 750;
}

.footer {
    text-align: center;
    color: #8492a6;
    font-size: 11px;
    border-top: 1px solid #e1e8f0;
    padding-top: 15px;
    margin-top: 25px;
}
</style>
""", unsafe_allow_html=True)


# ================= HEADER =================
st.markdown("""
<div class="hero">
    <h1>💼 Income Prediction System</h1>
    <p>
        Prediksi kategori pendapatan individu menggunakan
        Machine Learning dengan algoritma Random Forest.
    </p>
</div>
""", unsafe_allow_html=True)



# ================= LOAD MODEL JOBLIB =================

@st.cache_resource
def load_model():

    # Lokasi folder yang sama dengan app.py
    app_dir = Path(__file__).resolve().parent

    # Mencari file JOBLIB
    model_files = list(app_dir.glob("*.joblib"))

    # Memastikan file tersedia
    if len(model_files) == 0:
        raise FileNotFoundError(
            "File JOBLIB tidak ditemukan. "
            "Pastikan file model sudah diunggah "
            "ke repository GitHub bersama app.py."
        )

    # Memastikan hanya ada satu file model
    if len(model_files) > 1:
        nama_file = [f.name for f in model_files]
        raise RuntimeError(
            f"Ditemukan lebih dari satu file JOBLIB: {nama_file}. "
            "Sisakan satu file model yang benar."
        )

    # Memuat model hasil training Google Colab
    model = joblib.load(model_files[0])

    return model, model_files[0].name


try:
    with st.spinner("Memuat model Random Forest terbaik..."):
        model, model_filename = load_model()

    st.caption(f"Model aktif: {model_filename}")

except Exception as e:
    st.error(f"Gagal memuat model JOBLIB: {e}")
    st.stop()


# ================= INPUT FORM =================
