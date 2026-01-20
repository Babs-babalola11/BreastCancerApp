# ================================
# Breast Cancer Classification
# Educational Use Only
# ================================

import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

import joblib


# -------------------------------
# 1. Load Dataset
# -------------------------------
data = load_breast_cancer()

X = data.data
y = data.target

feature_names = data.feature_names
target_names = data.target_names


# -------------------------------
# 2. Convert to DataFrame
# -------------------------------
df = pd.DataFrame(X, columns=feature_names)
df['diagnosis'] = y


# -------------------------------
# 3. Check for Missing Values
# -------------------------------
# (Breast Cancer dataset has none, but this step is required)
print("Missing values:\n", df.isnull().sum())


# -------------------------------
# 4. Feature Selection
# -------------------------------
X = df.drop('diagnosis', axis=1)
y = df['diagnosis']


# -------------------------------
# 5. Encode Target Variable
# -------------------------------
# Already encoded:
# 0 = Malignant
# 1 = Benign
print("\nTarget classes:", target_names)


# -------------------------------
# 6. Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# -------------------------------
# 7. Feature Scaling (MANDATORY)
# -------------------------------
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# -------------------------------
# 8. Train the Model
# -------------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)


# -------------------------------
# 9. Make Predictions
# -------------------------------
y_pred = model.predict(X_test_scaled)


# -------------------------------
# 10. Evaluate the Model
# -------------------------------
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\nModel Evaluation Metrics:")
print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1-score :", f1)


# -------------------------------
# 11. Save the Model and Scaler
# -------------------------------
joblib.dump(model, "breast_cancer_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nModel and scaler saved successfully.")


# -------------------------------
# 12. Reload Model (No Retraining)
# -------------------------------
loaded_model = joblib.load("breast_cancer_model.pkl")
loaded_scaler = joblib.load("scaler.pkl")


# -------------------------------
# 13. Make Prediction with Reloaded Model
# -------------------------------
sample = X_test.iloc[0:1]
sample_scaled = loaded_scaler.transform(sample)

prediction = loaded_model.predict(sample_scaled)

print("\nPrediction using reloaded model:")
print("Predicted class:", prediction[0])
print("Diagnosis:", target_names[prediction[0]])


# -------------------------------
# 14. Ethical Disclaimer
# -------------------------------
print("\nDISCLAIMER:")
print("This system is strictly for educational purposes only and must not be used as a medical diagnostic tool.")
