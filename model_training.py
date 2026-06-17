import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from xgboost import XGBClassifier
import joblib
import os

# Models folder banana
os.makedirs("models", exist_ok=True)

print("=" * 50)
print("   Disease Prediction — Model Training")
print("=" * 50)


# 1. HEART DISEASE

print("\n[1/3] Training Heart Disease Model...")

heart_df = pd.read_csv("data/heart.csv")
X_h = heart_df.drop("target", axis=1)
y_h = heart_df["target"]

X_h_train, X_h_test, y_h_train, y_h_test = train_test_split(
    X_h, y_h, test_size=0.2, random_state=42
)

scaler_h = StandardScaler()
X_h_train = scaler_h.fit_transform(X_h_train)
X_h_test  = scaler_h.transform(X_h_test)

model_h = XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')
model_h.fit(X_h_train, y_h_train)

acc_h = accuracy_score(y_h_test, model_h.predict(X_h_test))
auc_h = roc_auc_score(y_h_test, model_h.predict_proba(X_h_test)[:, 1])

joblib.dump(model_h,  "models/heart_model.pkl")
joblib.dump(scaler_h, "models/heart_scaler.pkl")

print(f"   Accuracy : {acc_h * 100:.2f}%")
print(f"   ROC-AUC  : {auc_h:.4f}")
print(classification_report(y_h_test, model_h.predict(X_h_test)))


# 2. DIABETES

print("\n[2/3] Training Diabetes Model...")

diabetes_df = pd.read_csv("data/diabetes.csv")
X_d = diabetes_df.drop("Outcome", axis=1)
y_d = diabetes_df["Outcome"]

X_d_train, X_d_test, y_d_train, y_d_test = train_test_split(
    X_d, y_d, test_size=0.2, random_state=42
)

scaler_d = StandardScaler()
X_d_train = scaler_d.fit_transform(X_d_train)
X_d_test  = scaler_d.transform(X_d_test)

model_d = XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')
model_d.fit(X_d_train, y_d_train)

acc_d = accuracy_score(y_d_test, model_d.predict(X_d_test))
auc_d = roc_auc_score(y_d_test, model_d.predict_proba(X_d_test)[:, 1])

joblib.dump(model_d,  "models/diabetes_model.pkl")
joblib.dump(scaler_d, "models/diabetes_scaler.pkl")

print(f"   Accuracy : {acc_d * 100:.2f}%")
print(f"   ROC-AUC  : {auc_d:.4f}")
print(classification_report(y_d_test, model_d.predict(X_d_test)))


# 3. BREAST CANCER

print("\n[3/3] Training Breast Cancer Model...")

bc = load_breast_cancer()
X_b = pd.DataFrame(bc.data, columns=bc.feature_names)
y_b = bc.target

X_b_train, X_b_test, y_b_train, y_b_test = train_test_split(
    X_b, y_b, test_size=0.2, random_state=42
)

scaler_b = StandardScaler()
X_b_train = scaler_b.fit_transform(X_b_train)
X_b_test  = scaler_b.transform(X_b_test)

model_b = XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')
model_b.fit(X_b_train, y_b_train)

acc_b = accuracy_score(y_b_test, model_b.predict(X_b_test))
auc_b = roc_auc_score(y_b_test, model_b.predict_proba(X_b_test)[:, 1])

joblib.dump(model_b,  "models/breast_model.pkl")
joblib.dump(scaler_b, "models/breast_scaler.pkl")

print(f"   Accuracy : {acc_b * 100:.2f}%")
print(f"   ROC-AUC  : {auc_b:.4f}")
print(classification_report(y_b_test, model_b.predict(X_b_test)))


# FINAL SUMMARY

print("=" * 50)
print("   ALL MODELS TRAINED & SAVED!")
print("=" * 50)
print(f"   Heart Disease  → {acc_h * 100:.2f}% accuracy")
print(f"   Diabetes       → {acc_d * 100:.2f}% accuracy")
print(f"   Breast Cancer  → {acc_b * 100:.2f}% accuracy")
print("\n   Models saved in: models/")
print("   Run app.py next: streamlit run app.py")
