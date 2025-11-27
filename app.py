import streamlit as st
import joblib
import numpy as np
import pandas as pd

# ============================================================
# LOAD MODEL
# ============================================================
try:
    data = joblib.load("model_depression_lightgbm_fixed (1).joblib")
    model = data["model"]
    scaler = data["scaler"]
    ordinal_encoder = data["ordinal_encoder"]
    target_encoder = data["target_encoder"]
    cat_cols = data["cat_cols"]
    num_cols = data["num_cols"]
    FEATURE_ORDER = data["columns"]

except Exception as e:
    st.error(f"❌ Gagal memuat model: {e}")
    st.stop()

# ============================================================
# STREAMLIT UI
# ============================================================
st.set_page_config(page_title="Prediksi Depresi", page_icon="🧠")
st.title("🧠 Prediksi Depresi (Karyawan / Profesional)")

# --- Input Form ---
gender = st.selectbox("Gender", ["Male", "Female"])
age = st.slider("Age", 18, 60)
work_pressure = st.slider("Work Pressure (1–5)", 1, 5)
job_satisfaction = st.slider("Job Satisfaction (1–5)", 1, 5)

sleep_duration = st.selectbox("Sleep Duration", [
    "Less than 5 hours",
    "5-6 hours",
    "7-8 hours",
    "More than 8 hours",
])

diet = st.selectbox("Dietary Habits", ["Healthy", "Moderate", "Unhealthy"])
suicide = st.selectbox("Pernah memiliki pikiran bunuh diri?", ["No", "Yes"])
work_hours = st.slider("Work Hours", 0, 12)
financial_stress = st.slider("Financial Stress (1–5)", 1, 5)
family_history = st.selectbox("Riwayat Keluarga Gangguan Mental?", ["No", "Yes"])

# dictionary HARUS match fitur training
input_data = {
    "Gender": gender,
    "Age": age,
    "Work Pressure": work_pressure,
    "Job Satisfaction": job_satisfaction,
    "Sleep Duration": sleep_duration,
    "Dietary Habits": diet,
    "Have you ever had suicidal thoughts ?": suicide,
    "Work Hours": work_hours,
    "Financial Stress": financial_stress,
    "Family History of Mental Illness": family_history,
}

# ============================================================
# PREPROCESS SESUAI MODEL BARU
# ============================================================
def preprocess(data_dict):

    df = pd.DataFrame([data_dict])

    # ---- Pisahkan kategori & numerik sesuai training ----
    df_num = df[num_cols] if len(num_cols) > 0 else pd.DataFrame()
    df_cat = df[cat_cols] if len(cat_cols) > 0 else pd.DataFrame()

    # ---- Scaling numerik ----
    if scaler is not None and len(num_cols) > 0:
        X_num = scaler.transform(df_num)
    else:
        X_num = np.empty((len(df), 0))

    # ---- Encoding kategori ----
    if ordinal_encoder is not None and len(cat_cols) > 0:
        X_cat = ordinal_encoder.transform(df_cat)
    else:
        X_cat = np.empty((len(df), 0))

    # ---- Gabungkan hasil akhir ----
    X_final = np.hstack([X_num, X_cat])

    return X_final


# ============================================================
# PREDIKSI
# ============================================================
if st.button("Prediksi"):

    X = preprocess(input_data)
    raw_pred = model.predict(X)[0]

    # Label sudah berupa angka 0/1
    mapped_label = raw_pred

    st.subheader("Hasil Prediksi:")

    # -----------------------------------------
    # HASIL RISIKO DEPRESI
    # -----------------------------------------
    if mapped_label == 1:
        st.error("⚠️ Anda berpotensi mengalami depresi.")

        st.warning("📞 **Hotline & Layanan Bantuan Depresi (Indonesia)**")
        st.markdown("""
        - **Hotline Kemenkes RI**: 1500-567  
        - **Layanan Sehat Jiwa (SEJIWA)**: 119 ext 8    
        """)

        st.info("💡 **Saran:**\n"
                "- Cobalah berbicara dengan orang terdekat tentang apa yang Anda rasakan.\n"
                "- Jaga pola tidur, makan bergizi, dan kurangi tekanan kerja bila memungkinkan.\n"
                "- Pertimbangkan untuk berkonsultasi dengan psikolog atau profesional kesehatan mental.\n"
                "- Cari bantuan segera bila pikiran negatif semakin mengganggu.")

    else:
        st.success("😊 Anda tidak menunjukkan tanda-tanda depresi.")

        st.info("💡 **Saran untuk menjaga kesehatan mental:**\n"
                "- Istirahat cukup dan jaga keseimbangan antara kerja & kehidupan.\n"
                "- Lakukan olahraga ringan 20–30 menit per hari.\n"
                "- Kelola stres dengan hobi dan aktivitas positif.\n"
                "- Tetap bersosialisasi dengan teman atau keluarga.")


