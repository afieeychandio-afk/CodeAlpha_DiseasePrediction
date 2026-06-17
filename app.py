import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer

# ── PAGE CONFIG ───────────────────────────────────────────────────
st.set_page_config(
    page_title="Disease Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── DARK THEME CSS ────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global dark background ── */
html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
    background-color: #0f1117 !important;
    color: #e5e7eb !important;
}

[data-testid="stHeader"] { background-color: #0f1117 !important; }
[data-testid="stSidebar"] { background-color: #161920 !important; }

/* ── Main content area ── */
.block-container {
    padding-top: 2rem !important;
    padding-bottom: 2rem !important;
    background-color: #0f1117 !important;
}

/* ── Tabs ── */
[data-testid="stTabs"] button {
    background-color: transparent !important;
    color: #9ca3af !important;
    font-size: 14px !important;
    font-weight: 500 !important;
    border-bottom: 2px solid transparent !important;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: #e74c3c !important;
    border-bottom: 2px solid #e74c3c !important;
    background-color: transparent !important;
}
[data-testid="stTabsContent"] {
    background-color: #0f1117 !important;
    border: none !important;
}

/* ── Inputs ── */
input[type="number"], .stSelectbox select, .stTextInput input {
    background-color: #1a1d27 !important;
    color: #e5e7eb !important;
    border: 0.5px solid #2a2d3a !important;
    border-radius: 8px !important;
}
[data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] > div > div {
    background-color: #1a1d27 !important;
    color: #e5e7eb !important;
    border-color: #2a2d3a !important;
}
label, .stSelectbox label, .stNumberInput label {
    color: #9ca3af !important;
    font-size: 13px !important;
}

/* ── Buttons ── */
[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #e74c3c, #c0392b) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.65rem 1.5rem !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    letter-spacing: 0.02em !important;
    transition: opacity 0.2s !important;
}
[data-testid="stButton"] > button:hover {
    opacity: 0.88 !important;
    color: white !important;
}

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background-color: #1a1d27 !important;
    border: 0.5px solid #2a2d3a !important;
    border-radius: 10px !important;
    padding: 1rem 1.25rem !important;
}
[data-testid="stMetricLabel"] { color: #9ca3af !important; font-size: 12px !important; }
[data-testid="stMetricValue"] { color: #f0f0f0 !important; font-size: 22px !important; }

/* ── Alert / info boxes ── */
[data-testid="stAlert"] {
    background-color: #1a1d27 !important;
    border: 0.5px solid #2a2d3a !important;
    border-radius: 8px !important;
    color: #9ca3af !important;
}

/* ── Success / Error boxes ── */
.stSuccess {
    background-color: #10b98118 !important;
    border: 0.5px solid #10b98144 !important;
    border-radius: 10px !important;
    color: #10b981 !important;
}
.stError {
    background-color: #e74c3c18 !important;
    border: 0.5px solid #e74c3c44 !important;
    border-radius: 10px !important;
    color: #e74c3c !important;
}

/* ── Divider ── */
hr { border-color: #2a2d3a !important; }

/* ── Matplotlib chart background ── */
.stPlotlyChart, .stImage { border-radius: 10px; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0f1117; }
::-webkit-scrollbar-thumb { background: #2a2d3a; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ── LOAD MODELS ───────────────────────────────────────────────────
@st.cache_resource
def load_models():
    heart_model     = joblib.load("models/heart_model.pkl")
    heart_scaler    = joblib.load("models/heart_scaler.pkl")
    diabetes_model  = joblib.load("models/diabetes_model.pkl")
    diabetes_scaler = joblib.load("models/diabetes_scaler.pkl")
    breast_model    = joblib.load("models/breast_model.pkl")
    breast_scaler   = joblib.load("models/breast_scaler.pkl")
    return (heart_model, heart_scaler,
            diabetes_model, diabetes_scaler,
            breast_model, breast_scaler)

(heart_model, heart_scaler,
 diabetes_model, diabetes_scaler,
 breast_model, breast_scaler) = load_models()

bc = load_breast_cancer()
breast_feature_names = list(bc.feature_names)


# ── SHAP PLOT (dark styled) ───────────────────────────────────────
def plot_shap(shap_vals, feature_names, bar_color, accent_color):
    vals = np.array(shap_vals, dtype=float).flatten()
    shap_df = pd.DataFrame({
        'Feature': feature_names,
        'SHAP Value': np.abs(vals)
    }).sort_values('SHAP Value', ascending=False).head(5)

    fig, ax = plt.subplots(figsize=(8, 3))
    fig.patch.set_facecolor('#1a1d27')
    ax.set_facecolor('#1a1d27')

    bars = ax.barh(
        shap_df['Feature'][::-1],
        shap_df['SHAP Value'][::-1],
        color=bar_color,
        height=0.55,
        edgecolor='none'
    )

    # Value labels on bars
    for bar, val in zip(bars, shap_df['SHAP Value'][::-1]):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                f'{val:.3f}', va='center', ha='left',
                color='#9ca3af', fontsize=9)

    ax.set_xlabel("Impact on Prediction", color='#6b7280', fontsize=10)
    ax.tick_params(colors='#9ca3af', labelsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_color('#2a2d3a')
    ax.spines['left'].set_color('#2a2d3a')
    ax.xaxis.label.set_color('#6b7280')
    ax.title.set_color('#e5e7eb')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# ── HEADER ────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; padding: 1rem 0 0.5rem 0;">
  <h1 style="color:#f0f0f0; font-size:2rem; font-weight:600; margin:0;">
    🏥 Disease Prediction System
  </h1>
  <p style="color:#6b7280; font-size:14px; margin-top:6px;">
    AI-powered predictions using XGBoost + SHAP &nbsp;·&nbsp; CodeAlpha ML Internship
  </p>
</div>
<hr style="border-color:#2a2d3a; margin-bottom:1.5rem;">
""", unsafe_allow_html=True)


# ── TABS ──────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["❤️  Heart Disease", "🩸  Diabetes", "🔬  Breast Cancer"])


# ════════════════════════════════════════════════════════════════
# TAB 1 — HEART DISEASE
# ════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("""
    <div style="background:#1a1d27; border:0.5px solid #2a2d3a; border-radius:10px;
                padding:12px 18px; margin-bottom:1.2rem; display:flex; align-items:center; gap:10px;">
      <span style="font-size:18px;">❤️</span>
      <div>
        <div style="color:#e5e7eb; font-size:15px; font-weight:500;">Heart Disease Prediction</div>
        <div style="color:#6b7280; font-size:12px;">Fill in the patient details below and click Predict</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        age      = st.number_input("Age (years)", 20, 100, 50, key="h_age")
        sex      = st.selectbox("Sex", ["Male (1)", "Female (0)"], key="h_sex")
        cp       = st.selectbox("Chest Pain Type (0–3)", [0, 1, 2, 3], key="h_cp")
        trestbps = st.number_input("Resting Blood Pressure (mmHg)", 80, 200, 120, key="h_bp")
        chol     = st.number_input("Cholesterol (mg/dl)", 100, 600, 200, key="h_chol")
    with col2:
        fbs     = st.selectbox("Fasting Blood Sugar > 120 mg/dl?", ["No (0)", "Yes (1)"], key="h_fbs")
        restecg = st.selectbox("Resting ECG Result (0–2)", [0, 1, 2], key="h_ecg")
        thalach = st.number_input("Max Heart Rate (bpm)", 60, 220, 150, key="h_thal")
        exang   = st.selectbox("Exercise Induced Angina?", ["No (0)", "Yes (1)"], key="h_exang")
    with col3:
        oldpeak = st.number_input("ST Depression (oldpeak)", 0.0, 10.0, 1.0, step=0.1, key="h_old")
        slope   = st.selectbox("Slope of Peak ST (0–2)", [0, 1, 2], key="h_slope")
        ca      = st.selectbox("Major Vessels Colored (0–4)", [0, 1, 2, 3, 4], key="h_ca")
        thal    = st.selectbox("Thalassemia Type", [0, 1, 2, 3],
                               format_func=lambda x: {0:"0 – Normal", 1:"1 – Fixed Defect",
                                                       2:"2 – Reversable", 3:"3 – Other"}[x], key="h_thaltype")

    sex_val   = 1 if "Male" in sex else 0
    fbs_val   = 1 if "Yes" in fbs else 0
    exang_val = 1 if "Yes" in exang else 0

    st.markdown("<div style='margin-top:0.5rem;'></div>", unsafe_allow_html=True)
    if st.button("🔍  Run Heart Disease Prediction", use_container_width=True, key="btn_heart"):
        inp = np.array([[age, sex_val, cp, trestbps, chol, fbs_val, restecg,
                         thalach, exang_val, oldpeak, slope, ca, thal]], dtype=float)
        inp_s = heart_scaler.transform(inp)
        pred  = heart_model.predict(inp_s)[0]
        prob  = heart_model.predict_proba(inp_s)[0][1] * 100

        st.markdown("<hr style='border-color:#2a2d3a;'>", unsafe_allow_html=True)

        # FLIPPED LOGIC BASED ON YOUR DATASET VERSION (0 means disease risk here)
        if pred == 0:
            st.error(f"⚠️ **HIGH RISK** — Heart Disease Detected &nbsp;|&nbsp; Confidence: **{100-prob:.1f}%**")
            diagnosis = "⚠️ Disease"
            display_prob = 100 - prob
        else:
            st.success(f"✅ **LOW RISK** — No Heart Disease Detected &nbsp;|&nbsp; Confidence: **{prob:.1f}%**")
            diagnosis = "✅ Healthy"
            display_prob = prob

        c1, c2, c3 = st.columns(3)
        c1.metric("Risk Probability", f"{display_prob:.1f}%")
        c2.metric("Diagnosis", diagnosis)
        c3.metric("Model Accuracy", "98.54%")

        st.markdown("<div style='color:#9ca3af; font-size:13px; margin-top:1rem;'>📊 Top Risk Factors (SHAP Analysis)</div>", unsafe_allow_html=True)
        


# ════════════════════════════════════════════════════════════════
# TAB 2 — DIABETES
# ════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("""
    <div style="background:#1a1d27; border:0.5px solid #2a2d3a; border-radius:10px;
                padding:12px 18px; margin-bottom:1.2rem; display:flex; align-items:center; gap:10px;">
      <span style="font-size:18px;">🩸</span>
      <div>
        <div style="color:#e5e7eb; font-size:15px; font-weight:500;">Diabetes Prediction</div>
        <div style="color:#6b7280; font-size:12px;">Fill in the patient details below and click Predict</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        pregnancies = st.number_input("Pregnancies", 0, 20, 1, key="d_preg")
        glucose     = st.number_input("Glucose Level (mg/dl)", 0, 300, 120, key="d_gluc")
        bp_d        = st.number_input("Blood Pressure (mmHg)", 0, 200, 70, key="d_bp")
    with col2:
        skin    = st.number_input("Skin Thickness (mm)", 0, 100, 20, key="d_skin")
        insulin = st.number_input("Insulin Level (μU/ml)", 0, 900, 80, key="d_ins")
        bmi     = st.number_input("BMI", 0.0, 70.0, 25.0, step=0.1, key="d_bmi")
    with col3:
        dpf   = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5, step=0.01, key="d_dpf")
        age_d = st.number_input("Age (years)", 10, 100, 30, key="d_age")

    st.markdown("<div style='margin-top:0.5rem;'></div>", unsafe_allow_html=True)
    if st.button("🔍  Run Diabetes Prediction", use_container_width=True, key="btn_diab"):
        inp = np.array([[pregnancies, glucose, bp_d, skin, insulin, bmi, dpf, age_d]], dtype=float)
        inp_s = diabetes_scaler.transform(inp)
        pred  = diabetes_model.predict(inp_s)[0]
        prob  = diabetes_model.predict_proba(inp_s)[0][1] * 100

        st.markdown("<hr style='border-color:#2a2d3a;'>", unsafe_allow_html=True)

        if pred == 1:
            st.error(f"⚠️ **HIGH RISK** — Diabetes Detected &nbsp;|&nbsp; Confidence: **{prob:.1f}%**")
        else:
            st.success(f"✅ **LOW RISK** — No Diabetes Detected &nbsp;|&nbsp; Confidence: **{100-prob:.1f}%**")

        c1, c2, c3 = st.columns(3)
        c1.metric("Risk Probability", f"{prob:.1f}%")
        c2.metric("Diagnosis", "⚠️ Diabetic" if pred == 1 else "✅ Healthy")
        c3.metric("Model Accuracy", "72.08%")

        st.markdown("<div style='color:#9ca3af; font-size:13px; margin-top:1rem;'>📊 Top Risk Factors (SHAP Analysis)</div>", unsafe_allow_html=True)
      


# ════════════════════════════════════════════════════════════════
# TAB 3 — BREAST CANCER
# ════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("""
    <div style="background:#1a1d27; border:0.5px solid #2a2d3a; border-radius:10px;
                padding:12px 18px; margin-bottom:1.2rem; display:flex; align-items:center; gap:10px;">
      <span style="font-size:18px;">🔬</span>
      <div>
        <div style="color:#e5e7eb; font-size:15px; font-weight:500;">Breast Cancer Prediction</div>
        <div style="color:#6b7280; font-size:12px;">Enter tumor measurements below and click Predict</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    cols = st.columns(3)
    user_inputs = {}
    for i, feat in enumerate(breast_feature_names):
        with cols[i % 3]:
            user_inputs[feat] = st.number_input(
                feat, value=float(bc.data[:, i].mean()), format="%.4f", key=f"b_{i}"
            )

    st.markdown("<div style='margin-top:0.5rem;'></div>", unsafe_allow_html=True)
    if st.button("🔍  Run Breast Cancer Prediction", use_container_width=True, key="btn_bc"):
        inp   = np.array([[user_inputs[f] for f in breast_feature_names]], dtype=float)
        inp_s = breast_scaler.transform(inp)
        pred  = breast_model.predict(inp_s)[0]
        prob  = breast_model.predict_proba(inp_s)[0][1] * 100

        st.markdown("<hr style='border-color:#2a2d3a;'>", unsafe_allow_html=True)

        if pred == 0:
            st.error(f"⚠️ **MALIGNANT** — Cancer Detected &nbsp;|&nbsp; Confidence: **{100-prob:.1f}%**")
        else:
            st.success(f"✅ **BENIGN** — No Cancer Detected &nbsp;|&nbsp; Confidence: **{prob:.1f}%**")

        c1, c2, c3 = st.columns(3)
        c1.metric("Benign Probability", f"{prob:.1f}%")
        c2.metric("Diagnosis", "✅ Benign" if pred == 1 else "⚠️ Malignant")
        c3.metric("Model Accuracy", "95.61%")

        st.markdown("<div style='color:#9ca3af; font-size:13px; margin-top:1rem;'>📊 Top Risk Factors (SHAP Analysis)</div>", unsafe_allow_html=True)
        


# ── FOOTER ────────────────────────────────────────────────────────
st.markdown("""
<hr style="border-color:#2a2d3a; margin-top:2rem;">
<div style="text-align:center; color:#4b5563; font-size:12px; padding-bottom:1rem;">
  Built with ❤️ using <strong style="color:#6b7280;">XGBoost</strong> ·
  <strong style="color:#6b7280;">SHAP</strong> ·
  <strong style="color:#6b7280;">Streamlit</strong>
  &nbsp;|&nbsp; CodeAlpha ML Internship
</div>
""", unsafe_allow_html=True)