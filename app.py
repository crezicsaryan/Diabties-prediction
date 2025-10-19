import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score
import joblib

# ---------------- Load dataset ----------------
df = pd.read_csv("diabetes_prediction_dataset.csv")
print("✅ Dataset loaded. Shape:", df.shape)
print(df.head(), "\n")

# ---------------- Preprocessing ----------------
# Encode categorical columns (sgender, smoking_history)
df = pd.get_dummies(df, columns=['sgender', 'smoking_history'], drop_first=True)

# Features and target
X = df.drop('diabetes', axis=1)
y = df['diabetes']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Scale numerical features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------- Train model ----------------
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_scaled, y_train)

# ---------------- Evaluate ----------------
y_pred = model.predict(X_test_scaled)
y_proba = model.predict_proba(X_test_scaled)[:, 1]

print("\n=== Evaluation ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_proba))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ---------------- Save model ----------------
joblib.dump(
    {"model": model, "scaler": scaler, "columns": X.columns.tolist()},
    "diabetes_model.pkl"
)
print("\n✅ Model saved to diabetes_model.pkl")
