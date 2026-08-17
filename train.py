import os
import joblib
import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef
)

def train_and_save():
    os.makedirs('model', exist_ok=True)

    # 1. Load Dataset (30 features, 569 instances)
    data = load_breast_cancer(as_frame=True)
    df = data.frame

    X = df.drop(columns=['target'])
    y = df['target']

    # 2. Train-Test Split (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 3. Scale Features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    joblib.dump(scaler, 'model/scaler.pkl')

    # Save test dataset for Streamlit testing
    test_df = pd.DataFrame(X_test, columns=X.columns)
    test_df['target'] = y_test.values
    test_df.to_csv('test_data.csv', index=False)
    print("test_data.csv saved successfully.")

    # 4. Define Models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "kNN": KNeighborsClassifier(n_neighbors=5),
        "Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=42)
    }

    # 5. Train & Evaluate
    results = []

    for name, model in models.items():
        # Scale inputs for distance/gradient based models, unscaled for trees
        if name in ["Logistic Regression", "kNN", "Naive Bayes"]:
            model.fit(X_train_scaled, y_train)
            preds = model.predict(X_test_scaled)
            probs = model.predict_proba(X_test_scaled)[:, 1]
        else:
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            probs = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, preds)
        auc = roc_auc_score(y_test, probs)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        mcc = matthews_corrcoef(y_test, preds)

        results.append({
            "ML Model Name": name,
            "Accuracy": round(acc, 4),
            "AUC": round(auc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1": round(f1, 4),
            "MCC": round(mcc, 4)
        })

        # Save trained model file
        filename = name.lower().replace(" ", "_") + ".pkl"
        joblib.dump(model, os.path.join('model', filename))

    summary_df = pd.DataFrame(results)
    print("\n--- Evaluation Summary ---")
    print(summary_df.to_string(index=False))

if __name__ == "__main__":
    train_and_save()