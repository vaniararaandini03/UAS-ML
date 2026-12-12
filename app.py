import calendar
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="CineScore AI", page_icon="🎬", layout="wide")

# GANTI dengan angka model final kamu (dari tabel2 di notebook)
METRIK = {"Accuracy": 0.7469, "Macro F1": 0.6512,
          "Recall (Bagus)": 0.3775, "ROC-AUC": 0.7485}

st.markdown("""
<style>
.stApp {background: radial-gradient(circle at 15% 0%, #2b0d18 0%, #0e0e14 45%, #07070b 100%);}
.block-container {padding-top: 2rem; max-width: 1200px;}
.hero {padding: 26px 32px; border-radius: 22px; margin-bottom: 18px;
       border: 1px solid rgba(255,255,255,.08);
       background: linear-gradient(135deg, rgba(229,9,20,.22), rgba(255,193,7,.07));}
.hero h1 {margin: 0; font-size: 2.1rem; letter-spacing: .5px;}
.hero p {margin: 6px 0 0; opacity: .7;}
.result {padding: 26px 28px; border-radius: 20px; border: 1px solid rgba(255,255,255,.1);
         background: rgba(255,255,255,.04);}
.label {font-size: .8rem; letter-spacing: 2px; opacity: .6; text-transform: uppercase;}
.big {font-size: 4.4rem; font-weight: 800; line-height: 1.05; margin: 6px 0;}
.badge {display: inline-block; padding: 6px 16px; border-radius: 99px; font-weight: 700;
        font-size: .95rem;}
.bar {height: 14px; border-radius: 99px; background: rgba(255,255,255,.12);
      position: relative; margin: 22px 0 8px;}
.fill {height: 100%; border-radius: 99px;}
.mark {position: absolute; top: -6px; width: 2px; height: 26px; background: #fff;}
.note {font-size: .8rem; opacity: .55;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def muat_model():
    return joblib.load("model_film.joblib")


paket = muat_model()
model, ambang = paket["model"], paket["ambang"]


def buat_df(year, runtime, budget_usd, bulan, genre, rating):
    """Membuat DataFrame input. runtime boleh satu angka atau array."""
    runtime = np.atleast_1d(runtime)
    n = len(runtime)
    return pd.DataFrame({
        "year": [year] * n,
        "runtime": runtime,
        "budget": [budget_usd] * n,
        "budget_missing": [int(np.isnan(budget_usd))] * n,
        "release_month": [bulan] * n,
        "genre": [genre] * n,
        "rating": [rating] * n,
    })


st.markdown("""
<div class="hero">
  <h1>🎬 CineScore AI</h1>
  <p>Prediksi apakah sebuah film tergolong <b>Bagus</b> (score ≥ 7) dari karakteristik dasarnya
  • Random Forest • Movie Industry Dataset (1980–2020)</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["🎯 Prediksi", "📊 Tentang Model"])

with tab1:
    kiri, kanan = st.columns([1, 1.15], gap="large")

    with kiri:
        with st.container(border=True):
            st.subheader("🎞️ Karakteristik Film")
            genre = st.selectbox("Genre", ["Action", "Adventure", "Animation", "Biography",
                                           "Comedy", "Crime", "Drama", "Horror", "Other"], index=6)
            c1, c2 = st.columns(2)
            rating = c1.selectbox("Rating usia", ["R", "PG-13", "PG", "G", "Unrated", "Other"])
            bulan = c2.selectbox("Bulan rilis", list(range(1, 13)), index=5,
                                 format_func=lambda m: calendar.month_name[m])
            year = st.slider("Tahun rilis", 1980, 2030, 2015)
            runtime = st.slider("Durasi (menit)", 60, 240, 120)
            tahu_budget = st.toggle("Saya tahu anggaran produksinya", value=True)
            budget_juta = st.slider("Anggaran (juta USD)", 1, 400, 40, disabled=not tahu_budget)

    budget_usd = float(budget_juta) * 1e6 if tahu_budget else float("nan")
    p = float(model.predict_proba(buat_df(year, runtime, budget_usd, bulan, genre, rating))[0, 1])
    bagus = p >= ambang
    warna = "#2ecc71" if bagus else "#f5a623"
    teks = "BAGUS" if bagus else "TIDAK BAGUS"

    with kanan:
        st.markdown(f"""
        <div class="result">
          <div class="label">Peluang film Bagus</div>
          <div class="big" style="color:{warna}">{p:.1%}</div>
          <span class="badge" style="background:{warna}22; color:{warna}; border:1px solid {warna}">
            Prediksi: {teks}</span>
          <div class="bar">
            <div class="fill" style="width:{p*100:.1f}%; background:{warna}"></div>
            <div class="mark" style="left:{ambang*100:.1f}%"></div>
          </div>
          <div class="note">Garis putih = ambang keputusan ({ambang:.2f}). Film diprediksi Bagus
          jika peluangnya berada di kanan garis.</div>
        </div>
        """, unsafe_allow_html=True)

        # Kurva: pengaruh durasi terhadap peluang (input lain tetap)
        rt = np.arange(60, 241, 5)
        pk = model.predict_proba(buat_df(year, rt, budget_usd, bulan, genre, rating))[:, 1]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rt, y=pk, mode="lines", line=dict(color="#e50914", width=3),
                                 fill="tozeroy", fillcolor="rgba(229,9,20,.12)", name="Peluang"))
        fig.add_hline(y=ambang, line_dash="dash", line_color="#ffffff",
                      annotation_text="ambang", annotation_position="top left")
        fig.add_trace(go.Scatter(x=[runtime], y=[p], mode="markers",
                                 marker=dict(size=14, color=warna, line=dict(color="white", width=2)),
                                 name="Film kamu"))
        fig.update_layout(template="plotly_dark", height=300, showlegend=False,
                          title="Pengaruh durasi terhadap peluang Bagus",
                          margin=dict(l=10, r=10, t=50, b=10),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          xaxis_title="Durasi (menit)", yaxis_title="Peluang Bagus",
                          yaxis=dict(range=[0, 1], tickformat=".0%"))
        st.plotly_chart(fig)

with tab2:
    st.subheader("Performa model pada data uji")
    cols = st.columns(len(METRIK))
    for col, (nama, nilai) in zip(cols, METRIK.items()):
        col.metric(nama, f"{nilai:.4f}")
    st.markdown("""
- **Algoritma:** Random Forest Classifier dalam satu pipeline (imputasi, one-hot encoding, model).
- **Target:** Bagus (score ≥ 7) vs Tidak Bagus (score < 7); kelas tidak seimbang (±30% : 70%).
- **Fitur:** genre, rating usia, tahun, durasi, anggaran, penanda anggaran kosong, dan bulan rilis.
- **Keterbatasan:** model hanya mengenali sebagian film Bagus (recall rendah) dan hanya memakai
  karakteristik dasar film, sehingga hasilnya menggambarkan pola pada dataset,
  **bukan penilaian mutlak kualitas film**.
    """)
