import calendar
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Kualitas Film", page_icon="🎬")

@st.cache_resource
def muat_model():
    return joblib.load("model_film.joblib")

paket = muat_model()
model, ambang = paket["model"], paket["ambang"]

st.title("🎬 Prediksi Kualitas Film")
st.write("Model Random Forest memprediksi apakah film **Bagus** (score ≥ 7) "
         "atau **Tidak Bagus** (score < 7) dari karakteristik dasarnya.")

genre = st.selectbox("Genre", ["Action", "Adventure", "Animation", "Biography",
                               "Comedy", "Crime", "Drama", "Horror", "Other"])
rating = st.selectbox("Rating usia", ["R", "PG-13", "PG", "G", "Unrated", "Other"])
year = st.number_input("Tahun rilis", 1980, 2035, 2015)
runtime = st.number_input("Durasi (menit)", 40, 400, 105)
tahu_budget = st.checkbox("Saya tahu anggaran produksinya", value=True)
budget = st.number_input("Anggaran (USD)", 1000, 1_000_000_000, 20_000_000,
                         step=1_000_000, disabled=not tahu_budget)
bulan = st.selectbox("Bulan rilis", list(range(1, 13)),
                     format_func=lambda m: calendar.month_name[m])

if st.button("Prediksi"):
    data = pd.DataFrame([{
        "year": year, "runtime": runtime,
        "budget": budget if tahu_budget else np.nan,
        "budget_missing": 0 if tahu_budget else 1,
        "release_month": bulan, "genre": genre, "rating": rating,
    }])
    p = model.predict_proba(data)[0, 1]
    if p >= ambang:
        st.success(f"Prediksi: **Bagus** (peluang {p:.1%})")
    else:
        st.warning(f"Prediksi: **Tidak Bagus** (peluang Bagus {p:.1%})")
    st.caption(f"Ambang keputusan: {ambang:.2f}. Hasil hanya menggambarkan pola pada "
               "dataset, bukan penilaian mutlak kualitas film.")
