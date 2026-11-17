import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Set page configuration
st.set_page_config(
    page_title="Heart Guard AI - Risk Predictor",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling - Theme Compatible (Light & Dark mode safe)
st.markdown(
    """
<style>
    /* Gradient Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
        padding: 2rem;
        border-radius: 14px;
        color: white !important;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0,0,0,0.15);
    }
    .hero-banner h1 {
        color: #ffffff !important;
        font-size: 2.2rem !important;
        font-weight: 800 !important;
        margin-bottom: 0.4rem !important;
        padding-top: 0 !important;
    }
    .hero-banner p {
        color: #e0f2fe !important;
        font-size: 1.05rem !important;
        margin: 0 !important;
    }
    
    /* Custom button styling */
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
        color: white !important;
        font-weight: 700;
        font-size: 1.05rem;
        padding: 0.6rem 1.2rem;
        border-radius: 10px;
        border: none;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.3);
    }
    .stButton>button:hover {
        background: linear-gradient(135deg, #1d4ed8 0%, #1e40af 100%);
        box-shadow: 0 6px 16px rgba(37, 99, 235, 0.45);
    }
</style>
""",
    unsafe_allow_html=True,
)


# Load model artifacts
@st.cache_resource
def load_artifacts():
    columns = joblib.load("columns.pkl")
    scaler = joblib.load("scaler.pkl")
    knn = joblib.load("KNN_heart.pkl")
    return columns, scaler, knn


try:
    columns, scaler, knn = load_artifacts()
except Exception as e:
    st.error(f"Error loading model files: {e}")
    st.stop()

# Header Hero Banner (Single fully enclosed HTML block)
st.markdown(
    """
<div class="hero-banner">
    <h1>🫀 Heart Guard AI Risk Predictor</h1>
    <p>Clinical Decision Support System powered by K-Nearest Neighbors Machine Learning</p>
</div>
""",
    unsafe_allow_html=True,
)

# Main Application Layout
col_left, col_right = st.columns([3, 2], gap="large")

with col_left:
    st.subheader("👤 1. Patient Vitals & Demographics")

    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input(
            "Age (Years)", min_value=18, max_value=100, value=54, step=1
        )
    with c2:
        sex = st.selectbox("Sex", options=["Male", "Female"], index=0)
    with c3:
        fasting_bs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dL",
            options=["No (Normal)", "Yes (Elevated)"],
            index=0,
        )

    c4, c5 = st.columns(2)
    with c4:
        resting_bp = st.number_input(
            "Resting Blood Pressure (mm Hg)",
            min_value=80,
            max_value=220,
            value=130,
            step=1,
        )
    with c5:
        cholesterol = st.number_input(
            "Serum Cholesterol (mg/dL)", min_value=80, max_value=600, value=240, step=1
        )

    st.divider()

    st.subheader("🩺 2. Cardiac & Diagnostic Indicators")

    d1, d2 = st.columns(2)
    with d1:
        chest_pain = st.selectbox(
            "Chest Pain Type",
            options=[
                "Asymptomatic (ASY)",
                "Atypical Angina (ATA)",
                "Non-Anginal Pain (NAP)",
                "Typical Angina (TA)",
            ],
            index=0,
        )
        max_hr = st.slider(
            "Maximum Heart Rate Achieved (bpm)", min_value=60, max_value=220, value=140
        )
        exercise_angina = st.selectbox(
            "Exercise-Induced Angina", options=["No", "Yes"], index=0
        )

    with d2:
        resting_ecg = st.selectbox(
            "Resting ECG Results",
            options=[
                "Normal",
                "ST-T Wave Abnormality (ST)",
                "Left Ventricular Hypertrophy (LVH)",
            ],
            index=0,
        )
        oldpeak = st.number_input(
            "ST Depression / Oldpeak", min_value=0.0, max_value=7.0, value=1.0, step=0.1
        )
        st_slope = st.selectbox(
            "Peak Exercise ST Segment Slope",
            options=["Upward (Up)", "Flat", "Downward (Down)"],
            index=1,
        )

# Feature Vector Construction
input_data = pd.DataFrame(0, index=[0], columns=columns)
input_data.loc[0, "Age"] = age
input_data.loc[0, "RestingBP"] = resting_bp
input_data.loc[0, "Cholesterol"] = cholesterol
input_data.loc[0, "FastingBS"] = 1 if "Yes" in fasting_bs else 0
input_data.loc[0, "MaxHR"] = max_hr
input_data.loc[0, "Oldpeak"] = oldpeak

# Categorical One-Hot Encoding
input_data.loc[0, "Sex_M"] = 1 if sex == "Male" else 0

if "ATA" in chest_pain:
    input_data.loc[0, "ChestPainType_ATA"] = 1
elif "NAP" in chest_pain:
    input_data.loc[0, "ChestPainType_NAP"] = 1
elif "TA" in chest_pain:
    input_data.loc[0, "ChestPainType_TA"] = 1

if "Normal" in resting_ecg:
    input_data.loc[0, "RestingECG_Normal"] = 1
elif "(ST)" in resting_ecg:
    input_data.loc[0, "RestingECG_ST"] = 1

input_data.loc[0, "ExerciseAngina_Y"] = 1 if exercise_angina == "Yes" else 0

if "Flat" in st_slope:
    input_data.loc[0, "ST_Slope_Flat"] = 1
elif "Up" in st_slope:
    input_data.loc[0, "ST_Slope_Up"] = 1

# Scaling & Model Inference
scaled_features = scaler.transform(input_data)
prediction = knn.predict(scaled_features)[0]
probabilities = knn.predict_proba(scaled_features)[0]

prob_disease = probabilities[1] * 100
prob_normal = probabilities[0] * 100

with col_right:
    st.subheader("📊 Diagnosis & Risk Report")

    m1, m2 = st.columns(2)
    with m1:
        st.metric(label="Heart Disease Risk", value=f"{prob_disease:.1f}%")
    with m2:
        st.metric(label="Normal / Low Risk", value=f"{prob_normal:.1f}%")

    st.progress(int(prob_disease))

    if prediction == 1:
        st.error(
            f"### 🚨 High Risk of Heart Disease Detected\n\n"
            f"The KNN classification model ($K=5$) estimates a **{prob_disease:.1f}% probability** "
            f"of an underlying cardiac condition based on the patient's clinical metrics."
        )
    else:
        st.success(
            f"### ✅ Low Risk / Normal Profile\n\n"
            f"The KNN classification model ($K=5$) evaluates the patient profile at **{prob_normal:.1f}% confidence** "
            f"for normal cardiac parameters."
        )

    st.markdown("---")
    st.subheader("🔍 Input Feature Summary")
    summary_df = pd.DataFrame(
        {
            "Parameter": [
                "Age / Sex",
                "Blood Pressure",
                "Cholesterol",
                "Chest Pain",
                "Exercise Angina",
                "ST Slope",
            ],
            "Value": [
                f"{age} yrs ({sex})",
                f"{resting_bp} mmHg",
                f"{cholesterol} mg/dL",
                chest_pain.split(" (")[0],
                exercise_angina,
                st_slope.split(" (")[0],
            ],
        }
    )
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

st.markdown("---")
st.caption(
    "⚕️ **Medical Disclaimer**: This application is built for decision support and demonstration purposes using machine learning models trained on benchmark medical datasets. It does not replace professional clinical evaluation or diagnostic testing."
)
