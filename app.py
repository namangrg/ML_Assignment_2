import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef,
    confusion_matrix, classification_report
)

st.set_page_config(page_title="ML Classifier Benchmark", layout="wide")

st.title("📊 Machine Learning Classification Model Evaluator")
st.markdown("Upload test dataset (CSV), select trained classification models, and compare performance metrics.")

# Sidebar Upload & Model Selection
st.sidebar.header("1. Data & Model Setup")
uploaded_file = st.sidebar.file_uploader("Upload Test Dataset (CSV)", type=["csv"])

model_options = {
    "Logistic Regression": "model/logistic_regression.pkl",
    "Decision Tree": "model/decision_tree.pkl",
    "kNN": "model/knn.pkl",
    "Naive Bayes": "model/naive_bayes.pkl",
    "Random Forest": "model/random_forest.pkl",
    "AdaBoost": "model/adaboost.pkl"
}

selected_model_name = st.sidebar.selectbox("Select ML Model", list(model_options.keys()))

if uploaded_file is not None:
    test_df = pd.read_csv(uploaded_file)
    st.sidebar.success("Dataset loaded successfully!")
    
    if 'target' not in test_df.columns:
        st.error("Uploaded CSV must contain a 'target' column.")
    else:
        X_test = test_df.drop(columns=['target'])
        y_test = test_df['target']

        # Load Scaler & Model
        scaler = joblib.load('model/scaler.pkl')
        model = joblib.load(model_options[selected_model_name])

        # Preprocess features
        if selected_model_name in ["Logistic Regression", "kNN", "Naive Bayes"]:
            X_eval = scaler.transform(X_test)
        else:
            X_eval = X_test

        preds = model.predict(X_eval)
        probs = model.predict_proba(X_eval)[:, 1] if hasattr(model, "predict_proba") else preds

        # Metrics Calculation
        acc = accuracy_score(y_test, preds)
        auc = roc_auc_score(y_test, probs)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        mcc = matthews_corrcoef(y_test, preds)

        # Display Metrics Dashboard
        st.subheader(f"📈 Evaluation Metrics for **{selected_model_name}**")
        col1, col2, col3, col4, col5, col6 = st.columns(6)
        col1.metric("Accuracy", f"{acc:.4f}")
        col2.metric("AUC Score", f"{auc:.4f}")
        col3.metric("Precision", f"{prec:.4f}")
        col4.metric("Recall", f"{rec:.4f}")
        col5.metric("F1 Score", f"{f1:.4f}")
        col6.metric("MCC", f"{mcc:.4f}")

        st.markdown("---")

        # Display Visuals
        c1, c2 = st.columns([1, 1])

        with c1:
            st.subheader("📌 Confusion Matrix")
            cm = confusion_matrix(y_test, preds)
            fig, ax = plt.subplots(figsize=(4, 3))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                        xticklabels=['Benign (1)', 'Malignant (0)'],
                        yticklabels=['Benign (1)', 'Malignant (0)'])
            plt.ylabel('Actual Label')
            plt.xlabel('Predicted Label')
            st.pyplot(fig)

        with c2:
            st.subheader("📋 Classification Report")
            report_dict = classification_report(y_test, preds, output_dict=True)
            report_df = pd.DataFrame(report_dict).transpose()
            st.dataframe(report_df.style.format("{:.4f}"))

else:
    st.info("👈 Please upload `test_data.csv` using the sidebar to run model evaluations.")