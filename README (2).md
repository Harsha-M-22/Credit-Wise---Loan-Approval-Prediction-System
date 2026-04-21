# 💳 CreditWise – Loan Approval Prediction System

> An AI-powered loan eligibility predictor built with Python, Scikit-learn, and Streamlit.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red?logo=streamlit)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-orange?logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Project Overview

CreditWise is a machine learning project that predicts whether a loan application will be **Approved ✅** or **Rejected ❌** based on applicant financial and personal details.

### 🎯 Problem Statement
Banks and financial institutions process thousands of loan applications daily. This system automates the eligibility prediction using historical data and trained ML models — reducing manual effort and improving consistency.

---

## 🚀 Live Demo

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app-name.streamlit.app)

> Replace the link above after deploying on Streamlit Cloud.

---

## 📂 Project Structure

```
credit_wise_app/
│
├── app.py                  # Main Streamlit UI application
├── train_model.py          # Script to train & save the ML model
├── requirements.txt        # Python dependencies
├── loan_approval_data.csv  # Dataset (add your CSV here)
├── model.pkl               # Saved trained model (generated after training)
├── scaler.pkl              # Saved StandardScaler (generated after training)
└── README.md               # Project documentation
```

---

## 🛠️ Tech Stack

| Layer            | Technology              |
|------------------|-------------------------|
| Language         | Python 3.10+            |
| ML Models        | Scikit-learn            |
| Data Processing  | Pandas, NumPy           |
| Visualization    | Matplotlib, Seaborn     |
| UI / Frontend    | Streamlit               |
| Version Control  | Git + GitHub            |

---

## 🤖 Models Used

| Model               | Purpose                          |
|---------------------|----------------------------------|
| Logistic Regression | Baseline classifier              |
| KNN (k=5)           | Distance-based pattern matching  |
| **Naive Bayes**     | ✅ **Best model (highest precision)** |

---

## ⚙️ Features Used

| Feature              | Type        | Description                       |
|----------------------|-------------|-----------------------------------|
| Applicant_Income     | Numerical   | Monthly income of applicant       |
| Coapplicant_Income   | Numerical   | Co-applicant's monthly income     |
| Loan_Amount          | Numerical   | Requested loan amount             |
| Loan_Term            | Numerical   | Loan repayment period (months)    |
| Credit_Score         | Numerical   | CIBIL/credit score (300–900)      |
| DTI_Ratio            | Numerical   | Debt-to-Income ratio              |
| Savings              | Numerical   | Total savings amount              |
| Education_Level      | Categorical | Highest qualification             |
| Employment_Status    | Categorical | Salaried / Self-Employed / Other  |
| Marital_Status       | Categorical | Single / Married / Divorced       |
| Gender               | Categorical | Male / Female                     |
| Loan_Purpose         | Categorical | Home / Education / Business, etc. |
| Property_Area        | Categorical | Urban / Semiurban / Rural         |
| Employer_Category    | Categorical | Government / Private / NGO        |

---

## 📊 Preprocessing & Feature Engineering

1. **Missing value imputation** — mean for numeric, mode for categorical
2. **Label Encoding** — Education Level, Loan Approved (target)
3. **One-Hot Encoding** — Employment, Marital Status, Loan Purpose, Property Area, Gender, Employer Category
4. **Feature Engineering** — `DTI_Ratio²` and `Credit_Score²` (captures non-linearity)
5. **Train-Test Split** — 80% train / 20% test (`random_state=42`)
6. **StandardScaler** — fit on train set, applied to both sets

---

## 🏃 How to Run Locally

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/credit-wise-app.git
cd credit-wise-app
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Add Dataset
Place your `loan_approval_data.csv` file in the project root.

### 4. Train the Model
```bash
python train_model.py
```
This generates `model.pkl` and `scaler.pkl`.

### 5. Run the App
```bash
streamlit run app.py
```

---

## ☁️ Deploy on Streamlit Cloud (Free)

1. Push this project to a **public GitHub repository**
2. Go to [streamlit.io/cloud](https://streamlit.io/cloud) → **New App**
3. Connect your GitHub repo
4. Set **Main file path** → `app.py`
5. Click **Deploy** 🚀

> **Note:** Add `loan_approval_data.csv` to your repo, then run `train_model.py` locally and commit `model.pkl` + `scaler.pkl` too, OR add a data loading step inside `app.py` to train on startup.

---

## 📈 Project Completion Status

| Phase                         | Status     |
|-------------------------------|------------|
| Data Collection & Loading     | ✅ Done     |
| EDA (Exploratory Analysis)    | ✅ Done     |
| Data Preprocessing            | ✅ Done     |
| Encoding & Feature Scaling    | ✅ Done     |
| Feature Engineering           | ✅ Done     |
| Model Training (3 models)     | ✅ Done     |
| Model Evaluation & Selection  | ✅ Done     |
| Streamlit UI                  | ✅ Done     |
| Model Saving (Pickle)         | ✅ Done     |
| GitHub Deployment             | ✅ Done     |
| Streamlit Cloud Deployment    | 🔄 Pending  |
| Hyperparameter Tuning         | 🔄 Optional |
| SHAP / Explainability         | 🔄 Optional |

**Overall Completion: ~85%** 🎯

---

## 🔮 Future Improvements

- [ ] Add SHAP values for model explainability
- [ ] Hyperparameter tuning with GridSearchCV
- [ ] Add Random Forest / XGBoost models
- [ ] Add EDA visualizations tab in Streamlit
- [ ] Add user authentication
- [ ] Connect to a real database (PostgreSQL / Firebase)
- [ ] Add loan EMI calculator

---

## 📄 License

This project is licensed under the **MIT License** — feel free to use and modify.

---

## 🙌 Acknowledgements

- [Scikit-learn Documentation](https://scikit-learn.org)
- [Streamlit Documentation](https://docs.streamlit.io)
- Dataset: `loan_approval_data.csv`
