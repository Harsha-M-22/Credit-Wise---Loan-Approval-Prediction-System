"""
train_model.py
Run this script ONCE to train the model and save model.pkl + scaler.pkl
Usage: python train_model.py
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

print("📦 Loading dataset...")
df = pd.read_csv("loan_approval_data.csv")
print(f"   Shape: {df.shape}")

# ── Impute Missing Values ─────────────────────────────────────────
print("🔧 Handling missing values...")
categorical_cols = df.select_dtypes(include=["object"]).columns
numerical_cols   = df.select_dtypes(include=["number"]).columns

num_imp = SimpleImputer(strategy="mean")
df[numerical_cols] = num_imp.fit_transform(df[numerical_cols])

cat_imp = SimpleImputer(strategy="most_frequent")
df[categorical_cols] = cat_imp.fit_transform(df[categorical_cols])

# ── Drop ID Column ────────────────────────────────────────────────
df = df.drop("Applicant_ID", axis=1)

# ── Label Encoding ────────────────────────────────────────────────
print("🏷️  Encoding categorical features...")
le = LabelEncoder()
df["Education_Level"] = le.fit_transform(df["Education_Level"])
df["Loan_Approved"]   = le.fit_transform(df["Loan_Approved"])

# ── One-Hot Encoding ──────────────────────────────────────────────
ohe_cols = ["Employment_Status", "Marital_Status", "Loan_Purpose",
            "Property_Area", "Gender", "Employer_Category"]
ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
encoded     = ohe.fit_transform(df[ohe_cols])
encoded_df  = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(ohe_cols), index=df.index)
df          = pd.concat([df.drop(columns=ohe_cols), encoded_df], axis=1)

# ── Feature Engineering ───────────────────────────────────────────
print("⚙️  Engineering features...")
df["DTI_Ratio_sq"]    = df["DTI_Ratio"] ** 2
df["Credit_Score_sq"] = df["Credit_Score"] ** 2
df = df.drop(columns=["DTI_Ratio", "Credit_Score"])

# ── Split & Scale ─────────────────────────────────────────────────
X = df.drop("Loan_Approved", axis=1)
y = df["Loan_Approved"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler        = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ── Train All Models ──────────────────────────────────────────────
print("\n🤖 Training models...")

models = {
    "Logistic Regression": LogisticRegression(),
    "KNN":                 KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes":         GaussianNB(),
}

best_model      = None
best_precision  = 0
best_name       = ""

for name, m in models.items():
    m.fit(X_train_scaled, y_train)
    y_pred = m.predict(X_test_scaled)
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    print(f"\n   {name}")
    print(f"   Accuracy : {acc:.4f}  Precision: {prec:.4f}  Recall: {rec:.4f}  F1: {f1:.4f}")
    if prec > best_precision:
        best_precision = prec
        best_model     = m
        best_name      = name

print(f"\n🏆 Best model: {best_name} (Precision = {best_precision:.4f})")

# ── Save Artifacts ────────────────────────────────────────────────
print("\n💾 Saving model.pkl and scaler.pkl ...")
with open("model.pkl", "wb") as f:
    pickle.dump(best_model, f)
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("✅ Done! Run: streamlit run app.py")
