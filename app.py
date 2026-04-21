import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import streamlit.components.v1 as components


# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CreditWise – Loan Approval Predictor",
    page_icon="💳",
    layout="wide",
)

# ── Google Analytics ─────────────────────────────────────────────
components.html("""
    <script async src="https://www.googletagmanager.com/gtag/js?id=YOUR_GA_ID"></script>
    <script>
        window.dataLayer = window.dataLayer || [];
        function gtag(){dataLayer.push(arguments);}
        gtag('js', new Date());
        gtag('config', 'YOUR_GA_ID');
    </script> 
""", height=0)

# ── CSS Styling ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1a237e;
        text-align: center;
    }
    .subtitle {
        font-size: 1.1rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-approved {
        background: #e8f5e9;
        border-left: 6px solid #2e7d32;
        padding: 1.2rem;
        border-radius: 8px;
        font-size: 1.3rem;
        font-weight: 600;
        color: #2e7d32;
    }
    .result-rejected {
        background: #ffebee;
        border-left: 6px solid #c62828;
        padding: 1.2rem;
        border-radius: 8px;
        font-size: 1.3rem;
        font-weight: 600;
        color: #c62828;
    }
    .stButton>button {
        background-color: #1a237e;
        color: white;
        font-size: 1rem;
        padding: 0.6rem 2rem;
        border-radius: 8px;
        width: 100%;
    }
    .stButton>button:hover {
        background-color: #283593;
        color: white;
    }
    .metric-box {
        background: #f5f5f5;
        border-radius: 8px;
        padding: 0.8rem;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ── Load Model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    if os.path.exists("model.pkl") and os.path.exists("scaler.pkl"):
        with open("model.pkl", "rb") as f:
            model = pickle.load(f)
        with open("scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        return model, scaler
    return None, None

model, scaler = load_model()

# ── Sidebar Navigation ────────────────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/color/96/bank-card-back-side.png", width=80)
st.sidebar.title("CreditWise")
page = st.sidebar.radio(
    "Navigate",
    ["🏠 Home", "📋 Loan Application", "📊 Model Info", "ℹ️ About"]
)

# ═══════════════════════════════════════════════════════════════════
# PAGE 1 – HOME
# ═══════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.markdown('<div class="main-title">💳 CreditWise Loan Approval System</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">AI-powered loan eligibility prediction using Machine Learning</div>', unsafe_allow_html=True)

    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### 🎯 Purpose")
        st.write("Predict whether a loan application will be **Approved** or **Rejected** based on applicant details using trained ML models.")
    with col2:
        st.markdown("### 🤖 Models Used")
        st.write("- Logistic Regression\n- K-Nearest Neighbors (KNN)\n- Naive Bayes *(Best Model)*")
    with col3:
        st.markdown("### 📂 Features")
        st.write("- Income, Credit Score\n- DTI Ratio, Savings\n- Employment, Education\n- Loan Purpose & more")

    st.markdown("---")
    st.markdown("### 🚀 How to Use")
    st.write("""
    1. Go to **📋 Loan Application** from the sidebar
    2. Fill in the applicant's details
    3. Click **Predict** to get the result instantly
    4. Check **📊 Model Info** for accuracy and evaluation details
    """)

    if model is None:
        st.warning("⚠️ No trained model found. Please run `train_model.py` first to generate `model.pkl` and `scaler.pkl`.")
    else:
        st.success("✅ Model loaded and ready for predictions!")

# ═══════════════════════════════════════════════════════════════════
# PAGE 2 – LOAN APPLICATION FORM
# ═══════════════════════════════════════════════════════════════════
elif page == "📋 Loan Application":
    st.markdown("## 📋 Loan Application Form")
    st.write("Fill in all the details below to check loan eligibility.")

    if model is None:
        st.error("❌ Model not loaded. Please run `train_model.py` first.")
    else:
        with st.form("loan_form"):
            st.markdown("### 👤 Personal Information")
            c1, c2, c3 = st.columns(3)
            with c1:
                gender = st.selectbox("Gender", ["Male", "Female"])
            with c2:
                marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
            with c3:
                education_level = st.selectbox("Education Level", ["High School", "Bachelor", "Master", "PhD"])

            st.markdown("### 💼 Employment & Income")
            c4, c5, c6 = st.columns(3)
            with c4:
                employment_status = st.selectbox("Employment Status", ["Salaried", "Self-Employed", "Unemployed"])
            with c5:
                employer_category = st.selectbox("Employer Category", ["Government", "Private", "NGO"])
            with c6:
                applicant_income = st.number_input("Applicant Income (₹)", min_value=0, value=50000, step=1000)

            c7, c8 = st.columns(2)
            with c7:
                coapplicant_income = st.number_input("Co-applicant Income (₹)", min_value=0, value=0, step=1000)
            with c8:
                savings = st.number_input("Total Savings (₹)", min_value=0, value=100000, step=5000)

            st.markdown("### 💳 Credit & Financial Details")
            c9, c10, c11 = st.columns(3)
            with c9:
                credit_score = st.slider("Credit Score", 300, 900, 650)
            with c10:
                dti_ratio = st.slider("DTI Ratio (%)", 0.0, 100.0, 30.0, 0.5)
            with c11:
                loan_amount = st.number_input("Loan Amount Requested (₹)", min_value=0, value=500000, step=10000)

            st.markdown("### 🏠 Loan Details")
            c12, c13, c14 = st.columns(3)
            with c12:
                loan_purpose = st.selectbox("Loan Purpose", ["Home", "Education", "Business", "Personal", "Medical"])
            with c13:
                property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])
            with c14:
                loan_term = st.number_input("Loan Term (months)", min_value=6, max_value=360, value=120, step=6)

            submitted = st.form_submit_button("🔍 Predict Loan Eligibility")

        if submitted:
            # ── Build input vector (matching training columns) ──
            edu_map = {"High School": 0, "Bachelor": 1, "Master": 2, "PhD": 3}
            education_encoded = edu_map[education_level]

            # OHE columns (drop='first' was used during training)
            emp_salaried    = 1 if employment_status == "Salaried" else 0
            emp_self        = 1 if employment_status == "Self-Employed" else 0

            mar_married     = 1 if marital_status == "Married" else 0
            mar_single      = 1 if marital_status == "Single" else 0

            lp_business     = 1 if loan_purpose == "Business" else 0
            lp_education    = 1 if loan_purpose == "Education" else 0
            lp_medical      = 1 if loan_purpose == "Medical" else 0
            lp_personal     = 1 if loan_purpose == "Personal" else 0

            pa_semiurban    = 1 if property_area == "Semiurban" else 0
            pa_urban        = 1 if property_area == "Urban" else 0

            gender_male     = 1 if gender == "Male" else 0

            ec_government   = 1 if employer_category == "Government" else 0
            ec_ngo          = 1 if employer_category == "NGO" else 0

            dti_sq          = dti_ratio ** 2
            credit_sq       = credit_score ** 2

            features = np.array([[
                applicant_income, coapplicant_income, loan_amount, loan_term,
                savings, education_encoded,
                dti_sq, credit_sq,
                emp_salaried, emp_self,
                mar_married, mar_single,
                lp_business, lp_education, lp_medical, lp_personal,
                pa_semiurban, pa_urban,
                gender_male,
                ec_government, ec_ngo
            ]])

            features_scaled = scaler.transform(features)
            prediction = model.predict(features_scaled)[0]
            probability = model.predict_proba(features_scaled)[0]

            st.markdown("---")
            st.markdown("### 🔎 Prediction Result")

            if prediction == 1:
                st.markdown(f'<div class="result-approved">✅ Loan APPROVED! (Confidence: {probability[1]*100:.1f}%)</div>', unsafe_allow_html=True)
                st.balloons()
            else:
                st.markdown(f'<div class="result-rejected">❌ Loan REJECTED (Confidence: {probability[0]*100:.1f}%)</div>', unsafe_allow_html=True)

            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("Approval Probability", f"{probability[1]*100:.1f}%")
            with col_b:
                st.metric("Rejection Probability", f"{probability[0]*100:.1f}%")

# ═══════════════════════════════════════════════════════════════════
# PAGE 3 – MODEL INFO
# ═══════════════════════════════════════════════════════════════════
elif page == "📊 Model Info":
    st.markdown("## 📊 Model Information & Evaluation")

    st.markdown("### 🏆 Models Trained")
    results = {
        "Model": ["Logistic Regression", "KNN (k=5)", "Naive Bayes"],
        "Best For": ["Baseline / Interpretable", "Pattern Matching", "Probabilistic (Best Precision)"],
        "Notes": ["Good accuracy, fast", "Good recall", "Highest precision – selected"],
    }
    st.table(pd.DataFrame(results))

    st.markdown("### 📈 Feature Engineering Done")
    st.write("""
    - `DTI_Ratio_sq` → DTI Ratio squared (captures non-linearity)
    - `Credit_Score_sq` → Credit Score squared (emphasizes high scores)
    - Original `DTI_Ratio` and `Credit_Score` dropped after squaring
    - One-Hot Encoding for: Employment Status, Marital Status, Loan Purpose, Property Area, Gender, Employer Category
    - Label Encoding for: Education Level, Loan Approved (target)
    - StandardScaler applied on all features before training
    """)

    st.markdown("### 🔬 Preprocessing Steps")
    st.write("""
    1. Load `loan_approval_data.csv`
    2. Impute missing values (mean for numerical, mode for categorical)
    3. Drop `Applicant_ID` column
    4. Label Encode `Education_Level` and `Loan_Approved`
    5. OneHot Encode categorical columns (drop='first')
    6. Feature Engineering (squared terms)
    7. Train-Test Split (80-20, random_state=42)
    8. StandardScaler fit on train, transform on both
    9. Train all 3 models, select Naive Bayes as best
    """)

    if model is not None:
        st.success("✅ Active model: **Naive Bayes (GaussianNB)** — loaded from `model.pkl`")
    else:
        st.warning("No model loaded. Run `train_model.py` to generate the model file.")

# ═══════════════════════════════════════════════════════════════════
# PAGE 4 – ABOUT
# ═══════════════════════════════════════════════════════════════════
elif page == "ℹ️ About":
    st.markdown("## ℹ️ About CreditWise")
    st.write("""
    **CreditWise** is an AI-powered loan eligibility prediction system built using Python and Machine Learning.

    ### 📌 Project Summary
    - **Domain:** FinTech / Credit Risk Analysis
    - **Type:** Binary Classification (Approved / Rejected)
    - **Dataset:** `loan_approval_data.csv`
    - **Best Model:** Naive Bayes (Gaussian)

    ### 🛠️ Tech Stack
    | Layer | Technology |
    |-------|-----------|
    | Language | Python 3.x |
    | ML Library | Scikit-learn |
    | Data Processing | Pandas, NumPy |
    | Visualization | Matplotlib, Seaborn |
    | UI / Deployment | Streamlit |
    | Version Control | Git + GitHub |

    ### 👨‍💻 Features
    - Clean UI with multi-page navigation
    - Real-time prediction with confidence score
    - Feature-engineered model for higher accuracy
    - Fully deployable on Streamlit Cloud

    ### 📁 Project Structure
    ```
    credit_wise_app/
    ├── app.py               # Main Streamlit application
    ├── train_model.py       # Model training script
    ├── requirements.txt     # Dependencies
    ├── model.pkl            # Saved ML model
    ├── scaler.pkl           # Saved scaler
    ├── loan_approval_data.csv
    └── README.md
    ```
    """)

    st.markdown("---")
    st.markdown("Made with ❤️ using Python & Streamlit")
