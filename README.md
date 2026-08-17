# Machine Learning Classification & Streamlit Deployment

## a. Problem Statement
The objective of this project is to implement, evaluate, and benchmark multiple machine learning classification algorithms on a high-dimensional medical diagnostic dataset (Breast Cancer Wisconsin Diagnostic dataset). The application classifies tissue sample measurements into binary target categories (Malignant vs. Benign) and serves predictions via an interactive web dashboard built with Streamlit.

## b. Dataset Description
- **Dataset Name**: Breast Cancer Wisconsin (Diagnostic) Dataset
- **Number of Instances**: 569
- **Number of Features**: 30 continuous predictive features
- **Target Variable**: `target` (1 = Benign, 0 = Malignant)
- **Source**: UCI Machine Learning Repository / scikit-learn built-in dataset

## c. GitHub Repository Link
https://github.com/namangrg/ML_Assignment_2

## d. Models Used & Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | 0.9825 | 0.9974 | 0.9730 | 1.0000 | 0.9863 | 0.9626 |
| **Decision Tree** | 0.9386 | 0.9351 | 0.9452 | 0.9583 | 0.9517 | 0.8690 |
| **kNN** | 0.9649 | 0.9881 | 0.9600 | 0.9861 | 0.9726 | 0.9250 |
| **Naive Bayes** | 0.9386 | 0.9864 | 0.9342 | 0.9722 | 0.9527 | 0.8688 |
| **Random Forest (Ensemble)** | 0.9561 | 0.9931 | 0.9467 | 0.9861 | 0.9660 | 0.9067 |
| **AdaBoost** | 0.9649 | 0.9917 | 0.9595 | 0.9861 | 0.9726 | 0.9250 |

### Performance Observations

| ML Model Name | Observation about model performance |
| :--- | :--- |
| **Logistic Regression** | Performed exceptionally well due to linearly separable features after standard scaling, achieving the highest overall F1 score (0.9863) and perfect Recall (1.0000). |
| **Decision Tree** | Slightly prone to variance and minor overfitting; yields reasonable interpretability but lower overall metrics compared to ensemble methods. |
| **kNN** | Delivered strong precision and recall when distance metrics were applied to standardized input features. |
| **Naive Bayes** | High baseline performance with zero tuning; slightly constrained by feature independence assumptions. |
| **Random Forest (Ensemble)** | Produced near-perfect AUC (0.9931) with high stability and generalization across all classes. |
| **Overall Winner for your dataset?** | **Logistic Regression** is the overall winner for this dataset, achieving an Accuracy of 0.9825, AUC of 0.9974, F1 Score of 0.9863, and MCC of 0.9626. |