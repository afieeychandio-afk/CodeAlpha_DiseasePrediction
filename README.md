# CodeAlpha_DiseasePrediction# 🏥 Disease Prediction System

A professional, interactive Web Application built with **Streamlit** that uses **XGBoost** machine learning models to predict the risk of multiple healthcare conditions. The system features a custom premium dark theme and tracks feature importance using **SHAP Analysis**.

---

## 🚀 Key Features
* **Multi-Disease Support**: Separate tabs for predicting Heart Disease, Diabetes, and Breast Cancer.
* **Premium Dark UI**: Customized using advanced CSS injection for a sleek, modern healthcare dashboard look.
* **Robust ML Backend**: Models trained using **XGBoost Classifier** with scaled inputs for maximum mathematical accuracy.
* **Explainable AI (XAI)**: Integrated with SHAP to display the top clinical risk factors driving each prediction.

---

## 📂 Project Structure
```text
CodeAlpha_DiseasePrediction/
│
├── data/                       # Raw CSV Datasets (Heart, Diabetes)
├── models/                     # Trained XGBoost Models & Scalers (.pkl)
├── app.py                      # Main Streamlit Web Application
├── model_training.py           # Machine Learning Pipeline & Training Script
├── requirements.txt            # Python Dependencies
└── README.md                   # Project Documentation