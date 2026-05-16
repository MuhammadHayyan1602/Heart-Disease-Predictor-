import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="CardioSense · Heart Risk AI",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

/* ── Root & Base ── */
:root {
    --bg:        #0a0e1a;
    --surface:   #111827;
    --surface2:  #1c2537;
    --border:    #1e2d45;
    --accent:    #e0443a;
    --accent2:   #f97316;
    --green:     #22c55e;
    --text:      #e8edf5;
    --muted:     #8b97ad;
    --radius:    14px;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 2.5rem 4rem; max-width: 1200px; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text) !important; }
[data-testid="stSidebar"] .stMarkdown h2 {
    font-family: 'Syne', sans-serif;
    font-size: 1.1rem;
    letter-spacing: .06em;
    text-transform: uppercase;
    color: var(--accent) !important;
    border-bottom: 1px solid var(--border);
    padding-bottom: .5rem;
    margin-bottom: 1rem;
}

/* ── Hero Header ── */
.hero {
    background: linear-gradient(135deg, #1a0a0a 0%, #0a101e 50%, #0a1a12 100%);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute; inset: 0;
    background: radial-gradient(ellipse 60% 80% at 90% 50%, rgba(224,68,58,.08) 0%, transparent 70%),
                radial-gradient(ellipse 40% 60% at 10% 80%, rgba(249,115,22,.05) 0%, transparent 70%);
}
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.6rem;
    font-weight: 800;
    letter-spacing: -.02em;
    line-height: 1.1;
    margin: 0;
    background: linear-gradient(90deg, #fff 0%, #e0443a 60%, #f97316 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-sub {
    font-size: .95rem;
    color: var(--muted);
    margin-top: .6rem;
    font-weight: 300;
}
.hero-badge {
    display: inline-flex; align-items: center; gap: .4rem;
    background: rgba(224,68,58,.12);
    border: 1px solid rgba(224,68,58,.25);
    color: #f87171;
    font-size: .72rem;
    font-weight: 600;
    letter-spacing: .08em;
    text-transform: uppercase;
    padding: .3rem .75rem;
    border-radius: 50px;
    margin-bottom: 1rem;
}

/* ── Cards ── */
.card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.5rem;
    margin-bottom: 1.25rem;
}
.card-title {
    font-family: 'Syne', sans-serif;
    font-size: .78rem;
    font-weight: 700;
    letter-spacing: .1em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 1.2rem;
    display: flex; align-items: center; gap: .5rem;
}
.card-title span { color: var(--accent); font-size: 1rem; }

/* ── Metric pills ── */
.metric-row { display: flex; gap: .75rem; flex-wrap: wrap; margin-bottom: 1.5rem; }
.metric-pill {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: .6rem 1rem;
    min-width: 100px;
    text-align: center;
}
.metric-pill .val {
    font-family: 'Syne', sans-serif;
    font-size: 1.4rem;
    font-weight: 700;
    color: var(--text);
}
.metric-pill .lbl { font-size: .7rem; color: var(--muted); margin-top: .15rem; }

/* ── Result cards ── */
.result-high {
    background: linear-gradient(135deg, rgba(224,68,58,.15), rgba(224,68,58,.05));
    border: 1px solid rgba(224,68,58,.4);
    border-radius: var(--radius);
    padding: 2rem;
    text-align: center;
}
.result-low {
    background: linear-gradient(135deg, rgba(34,197,94,.15), rgba(34,197,94,.05));
    border: 1px solid rgba(34,197,94,.4);
    border-radius: var(--radius);
    padding: 2rem;
    text-align: center;
}
.result-icon { font-size: 3.5rem; display: block; margin-bottom: .5rem; }
.result-label {
    font-family: 'Syne', sans-serif;
    font-size: 1.6rem;
    font-weight: 800;
}
.result-high .result-label { color: #f87171; }
.result-low .result-label { color: #4ade80; }
.result-sub { font-size: .9rem; color: var(--muted); margin-top: .4rem; }

/* ── Probability bar ── */
.prob-wrap { margin-top: 1.5rem; }
.prob-label { display: flex; justify-content: space-between; font-size: .8rem; color: var(--muted); margin-bottom: .4rem; }
.prob-track {
    height: 10px;
    background: var(--surface2);
    border-radius: 99px;
    overflow: hidden;
    border: 1px solid var(--border);
}
.prob-fill {
    height: 100%;
    border-radius: 99px;
    transition: width .8s ease;
}
.fill-high { background: linear-gradient(90deg, #e0443a, #f97316); }
.fill-low  { background: linear-gradient(90deg, #16a34a, #22c55e); }

/* ── Inputs ── */
div[data-baseweb="input"] input,
div[data-baseweb="select"] div[role="combobox"],
div[data-baseweb="slider"] {
    background: var(--surface2) !important;
    border-color: var(--border) !important;
    color: var(--text) !important;
    border-radius: 8px !important;
}
div[data-baseweb="select"] * { color: var(--text) !important; background: var(--surface2) !important; }
label { color: var(--muted) !important; font-size: .82rem !important; font-weight: 500 !important; }
.stNumberInput input { color: var(--text) !important; }

/* ── Predict Button ── */
.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #c0312a, #e0443a) !important;
    color: #fff !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    letter-spacing: .04em !important;
    border: none !important;
    border-radius: 10px !important;
    padding: .85rem 1.5rem !important;
    cursor: pointer !important;
    box-shadow: 0 4px 24px rgba(224,68,58,.35) !important;
    transition: all .2s !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #e0443a, #f97316) !important;
    box-shadow: 0 6px 30px rgba(224,68,58,.55) !important;
    transform: translateY(-1px) !important;
}

/* ── Divider ── */
hr { border-color: var(--border) !important; }

/* ── Footer ── */
.footer {
    text-align: center;
    color: var(--muted);
    font-size: .75rem;
    margin-top: 3rem;
    padding-top: 1.5rem;
    border-top: 1px solid var(--border);
}
.footer strong { color: var(--accent); }

/* ── Info box ── */
.info-box {
    background: rgba(59,130,246,.08);
    border: 1px solid rgba(59,130,246,.2);
    border-radius: 10px;
    padding: 1rem 1.2rem;
    font-size: .84rem;
    color: #93c5fd;
    margin-bottom: 1.5rem;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  ML PIPELINE  (your original logic, unchanged)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    df = pd.read_csv("heart.csv")
    X = df.drop("target", axis=1)
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test_s))
    return model, scaler, acc, len(df)


# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🫀 CardioSense")
    st.markdown("""
    <div style="font-size:.85rem;color:#8b97ad;line-height:1.7;">
    An AI-powered cardiovascular risk screening tool powered by
    <strong style="color:#e8edf5;">Logistic Regression</strong>
    trained on the <strong style="color:#e8edf5;">UCI Heart Disease</strong> dataset.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("## 📋 How It Works")
    st.markdown("""
    <ol style="font-size:.84rem;color:#8b97ad;line-height:2;padding-left:1.2rem;">
      <li>Enter patient clinical values</li>
      <li>Click <strong style="color:#e0443a;">Predict Risk</strong></li>
      <li>View risk level + probability</li>
    </ol>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("## 🧬 Tech Stack")
    techs = [("🐍", "Python 3"), ("📊", "Pandas"), ("🤖", "Scikit-Learn"),
             ("📈", "LogisticRegression"), ("⚖️", "StandardScaler"), ("🌐", "Streamlit")]
    for icon, name in techs:
        st.markdown(f"<div style='font-size:.83rem;color:#8b97ad;padding:.2rem 0'>{icon} {name}</div>",
                    unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("## ⚠️ Disclaimer")
    st.markdown("""
    <div style="font-size:.78rem;color:#8b97ad;line-height:1.6;background:rgba(224,68,58,.07);
    border:1px solid rgba(224,68,58,.2);border-radius:8px;padding:.8rem;">
    This tool is for <strong style="color:#f87171;">educational purposes only</strong>.
    Always consult a licensed medical professional for diagnosis.
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  LOAD MODEL
# ─────────────────────────────────────────────
try:
    model, scaler, acc, n_samples = load_model()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False


# ─────────────────────────────────────────────
#  HERO HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-badge">🔬 AI · Cardiology</div>
  <p class="hero-title">🫀 CardioSense<br>Heart Risk Predictor</p>
  <p class="hero-sub">
    Clinical-grade cardiovascular risk assessment powered by machine learning —
    enter patient parameters below for an instant prediction.
  </p>
</div>
""", unsafe_allow_html=True)

# Model stats
if model_loaded:
    col1, col2, col3, col4 = st.columns(4)
    metrics = [
        ("🎯", f"{acc*100:.1f}%", "Model Accuracy"),
        ("📂", str(n_samples), "Training Samples"),
        ("🧪", "13", "Clinical Features"),
        ("⚡", "LR", "Algorithm"),
    ]
    for col, (icon, val, lbl) in zip([col1, col2, col3, col4], metrics):
        with col:
            st.markdown(f"""
            <div class="metric-pill">
              <div class="val">{icon} {val}</div>
              <div class="lbl">{lbl}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # ─── Info Banner ───
    st.markdown("""
    <div class="info-box">
    ℹ️ Fill in all 13 clinical parameters below and click <strong>Predict Risk</strong>.
    Hover over field labels for guidance on accepted value ranges.
    </div>
    """, unsafe_allow_html=True)

    # ─────────────────────────────────────────
    #  INPUT FORM
    # ─────────────────────────────────────────
    left, right = st.columns([1.1, 1], gap="large")

    with left:
        # ── Section A: Demographics ──
        st.markdown("""<div class="card">
        <div class="card-title"><span>👤</span> Demographics & Vitals</div>""",
                    unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input("Age (years)", min_value=1, max_value=120, value=55,
                                  help="Patient age in years")
            trestbps = st.number_input("Resting BP (mmHg)", min_value=80, max_value=250,
                                       value=130, help="Resting blood pressure (80–200)")
        with c2:
            sex = st.selectbox("Biological Sex", options=[1, 0],
                               format_func=lambda x: "Male" if x == 1 else "Female",
                               help="1 = Male, 0 = Female")
            chol = st.number_input("Serum Cholesterol (mg/dL)", min_value=100,
                                   max_value=600, value=240, help="Serum cholesterol (100–600)")
        st.markdown("</div>", unsafe_allow_html=True)

        # ── Section B: Cardiac Tests ──
        st.markdown("""<div class="card">
        <div class="card-title"><span>❤️</span> Cardiac Measurements</div>""",
                    unsafe_allow_html=True)

        c3, c4 = st.columns(2)
        with c3:
            cp = st.selectbox("Chest Pain Type",
                              options=[0, 1, 2, 3],
                              format_func=lambda x: {
                                  0: "0 – Typical Angina",
                                  1: "1 – Atypical Angina",
                                  2: "2 – Non-Anginal Pain",
                                  3: "3 – Asymptomatic"
                              }[x], help="Type of chest pain experienced")
            thalach = st.number_input("Max Heart Rate (bpm)", min_value=60,
                                      max_value=250, value=150, help="Maximum heart rate achieved")
        with c4:
            restecg = st.selectbox("Resting ECG",
                                   options=[0, 1, 2],
                                   format_func=lambda x: {
                                       0: "0 – Normal",
                                       1: "1 – ST-T Abnormality",
                                       2: "2 – LV Hypertrophy"
                                   }[x], help="Resting electrocardiographic result")
            oldpeak = st.number_input("ST Depression (oldpeak)", min_value=0.0,
                                      max_value=10.0, value=1.5, step=0.1,
                                      help="ST depression induced by exercise vs rest")
        st.markdown("</div>", unsafe_allow_html=True)

        # ── Section C: Binary Flags ──
        st.markdown("""<div class="card">
        <div class="card-title"><span>🔬</span> Clinical Indicators</div>""",
                    unsafe_allow_html=True)

        c5, c6 = st.columns(2)
        with c5:
            fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dL",
                               options=[0, 1],
                               format_func=lambda x: "Yes (1)" if x == 1 else "No (0)",
                               help="Fasting blood sugar > 120 mg/dl")
            exang = st.selectbox("Exercise-Induced Angina",
                                 options=[0, 1],
                                 format_func=lambda x: "Yes (1)" if x == 1 else "No (0)",
                                 help="Exercise induced angina (1=yes, 0=no)")
        with c6:
            slope = st.selectbox("ST Slope",
                                 options=[0, 1, 2],
                                 format_func=lambda x: {
                                     0: "0 – Upsloping",
                                     1: "1 – Flat",
                                     2: "2 – Downsloping"
                                 }[x], help="Slope of peak exercise ST segment")
            ca = st.selectbox("Major Vessels Colored",
                              options=[0, 1, 2, 3],
                              format_func=lambda x: f"{x} vessel{'s' if x!=1 else ''}",
                              help="Number of major vessels (0–3) colored by fluoroscopy")

        thal = st.selectbox("Thalassemia",
                            options=[1, 2, 3],
                            format_func=lambda x: {
                                1: "1 – Normal",
                                2: "2 – Fixed Defect",
                                3: "3 – Reversible Defect"
                            }[x], help="Thalassemia type")
        st.markdown("</div>", unsafe_allow_html=True)

    # ─────────────────────────────────────────
    #  PREDICT & RESULT
    # ─────────────────────────────────────────
    with right:
        st.markdown("### 🚀 Run Analysis")
        predict_btn = st.button("🫀 Predict Heart Risk", use_container_width=True)

        if predict_btn:
            sample = pd.DataFrame([[
                age, sex, cp, trestbps, chol, fbs,
                restecg, thalach, exang, oldpeak, slope, ca, thal
            ]], columns=[
                "age", "sex", "cp", "trestbps", "chol", "fbs",
                "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"
            ])

            sample_scaled = scaler.transform(sample)
            prediction = model.predict(sample_scaled)[0]
            proba = model.predict_proba(sample_scaled)[0]
            risk_prob = proba[1] * 100
            safe_prob = proba[0] * 100

            if prediction == 1:
                fill_class = "fill-high"
                st.markdown(f"""
                <div class="result-high">
                  <span class="result-icon">⚠️</span>
                  <div class="result-label">High Risk Detected</div>
                  <div class="result-sub">This patient shows significant markers for cardiovascular disease.</div>
                  <div class="prob-wrap">
                    <div class="prob-label">
                      <span>Disease Probability</span>
                      <strong style="color:#f87171">{risk_prob:.1f}%</strong>
                    </div>
                    <div class="prob-track">
                      <div class="prob-fill {fill_class}" style="width:{risk_prob:.1f}%"></div>
                    </div>
                  </div>
                </div>""", unsafe_allow_html=True)
            else:
                fill_class = "fill-low"
                st.markdown(f"""
                <div class="result-low">
                  <span class="result-icon">✅</span>
                  <div class="result-label">Low Risk — Healthy</div>
                  <div class="result-sub">No significant cardiovascular risk markers detected.</div>
                  <div class="prob-wrap">
                    <div class="prob-label">
                      <span>Healthy Probability</span>
                      <strong style="color:#4ade80">{safe_prob:.1f}%</strong>
                    </div>
                    <div class="prob-track">
                      <div class="prob-fill {fill_class}" style="width:{safe_prob:.1f}%"></div>
                    </div>
                  </div>
                </div>""", unsafe_allow_html=True)

            # ── Patient Summary Card ──
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("""<div class="card">
            <div class="card-title"><span>📋</span> Patient Summary</div>""",
                        unsafe_allow_html=True)

            summary_data = {
                "Age": f"{age} yrs",
                "Sex": "Male" if sex == 1 else "Female",
                "Chest Pain": ["Typical", "Atypical", "Non-Anginal", "Asymptomatic"][cp],
                "Blood Pressure": f"{trestbps} mmHg",
                "Cholesterol": f"{chol} mg/dL",
                "Max HR": f"{thalach} bpm",
                "ST Depression": str(oldpeak),
                "Thalassemia": ["–", "Normal", "Fixed", "Reversible"][thal],
            }
            s1, s2 = st.columns(2)
            items = list(summary_data.items())
            for i, (k, v) in enumerate(items[:4]):
                with s1:
                    st.markdown(
                        f"<div style='font-size:.8rem;color:#8b97ad;padding:.3rem 0'>"
                        f"<strong style='color:#e8edf5'>{k}:</strong> {v}</div>",
                        unsafe_allow_html=True)
            for i, (k, v) in enumerate(items[4:]):
                with s2:
                    st.markdown(
                        f"<div style='font-size:.8rem;color:#8b97ad;padding:.3rem 0'>"
                        f"<strong style='color:#e8edf5'>{k}:</strong> {v}</div>",
                        unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        else:
            # Placeholder before prediction
            st.markdown("""
            <div style="background:var(--surface);border:1px dashed #1e2d45;border-radius:14px;
            padding:3rem 2rem;text-align:center;color:#8b97ad;margin-top:.5rem;">
              <div style="font-size:3rem;margin-bottom:1rem">🩺</div>
              <div style="font-family:'Syne',sans-serif;font-size:1rem;font-weight:600;
              color:#e8edf5;margin-bottom:.5rem">Awaiting Patient Data</div>
              <div style="font-size:.85rem;line-height:1.6">
                Fill in all 13 clinical parameters on the left,<br>
                then click <strong style="color:#e0443a">Predict Heart Risk</strong>.
              </div>
            </div>
            """, unsafe_allow_html=True)

else:
    # ── File not found error ──
    st.error("❌ **heart.csv not found!**")
    st.markdown("""
    <div class="card">
    <div class="card-title"><span>📂</span> Setup Instructions</div>
    <div style="font-size:.9rem;line-height:1.9;color:#8b97ad;">
      1. Download <strong style="color:#e8edf5">heart.csv</strong> from
         <a href="https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset"
            target="_blank" style="color:#e0443a">Kaggle Heart Disease Dataset</a><br>
      2. Place <code style="background:#1c2537;padding:.1rem .4rem;border-radius:4px">heart.csv</code>
         in the <strong style="color:#e8edf5">same folder</strong> as <code>app.py</code><br>
      3. Re-run: <code style="background:#1c2537;padding:.1rem .4rem;border-radius:4px">streamlit run app.py</code>
    </div>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────
st.markdown("""
<div class="footer">
  Built with <strong>❤️</strong> using <strong>Python · Scikit-Learn · Streamlit</strong>
  &nbsp;|&nbsp; 🫀 <strong>CardioSense</strong> &nbsp;|&nbsp;
  <em>For educational use only — not a substitute for medical advice.</em>
</div>
""", unsafe_allow_html=True)
