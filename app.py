import streamlit as st
import pandas as pd
import joblib

# === Load Model ===
model = joblib.load("employee_satisfaction_model.pkl")

# === Judul Aplikasi ===
st.title("💼 Employee Satisfaction Prediction App")
st.markdown("""
Aplikasi ini memprediksi apakah seorang karyawan **puas atau tidak puas**  
berdasarkan data seperti evaluasi, jam kerja, masa kerja, promosi, dan gaji.
""")

# === Input Data ===
st.sidebar.header("🧾 Masukkan Data Karyawan")

last_evaluation = st.sidebar.slider("Last Evaluation", 0.0, 1.0, 0.7)
average_montly_hours = st.sidebar.number_input("Average Monthly Hours", 100, 310, 200)
time_spend_company = st.sidebar.number_input("Years at Company", 1, 10, 3)
promotion_last_5years = st.sidebar.selectbox("Got Promotion in Last 5 Years?", [0, 1])
salary = st.sidebar.selectbox("Salary Level", ['low', 'medium', 'high'])

# === Encode Salary ===
salary_map = {'low': 0, 'medium': 1, 'high': 2}
salary_encoded = salary_map[salary]

# === Buat DataFrame untuk Prediksi ===
input_data = pd.DataFrame({
    'last_evaluation': [last_evaluation],
    'average_montly_hours': [average_montly_hours],
    'time_spend_company': [time_spend_company],
    'promotion_last_5years': [promotion_last_5years],
    'salary': [salary_encoded]
})

# === Prediksi ===
if st.sidebar.button("🔮 Prediksi"):
    pred = model.predict(input_data)
    prob = model.predict_proba(input_data)[0][1]

    if pred[0] == 1:
        st.success(f"✅ Karyawan ini diprediksi **PUAS** dengan probabilitas {prob:.2f}")
    else:
        st.error(f"⚠️ Karyawan ini diprediksi **TIDAK PUAS** dengan probabilitas {1 - prob:.2f}")

    st.subheader("📊 Detail Input Data")
    st.dataframe(input_data)
