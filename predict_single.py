import numpy as np
import joblib

# ---------------- Load Saved Model ----------------
bundle = joblib.load("diabetes_model.pkl")
model = bundle["model"]
scaler = bundle["scaler"]
columns = bundle["columns"]

print("✅ Model loaded. Columns expected:\n", columns, "\n")

# ---------------- Example Patient Input ----------------
# Order must match "columns" printed above
# Example values:
# age=45, hypertension=0, heart_disease=0, bmi=28.5, HbA1c=5.5, glucose=150
# gender=Male, smoking_history=never
sample = {
    "age": 45,
    "hypertension": 0,
    "heart_disease": 0,
    "bmi": 28.5,
    "HbA1c_level": 5.5,
    "blood_glucose_level": 150,
    "sgender_Male": 1,
    "sgender_Other": 0,
    "smoking_history_current": 0,
    "smoking_history_former": 0,
    "smoking_history_never": 1,
    "smoking_history_not current": 0,
    "smoking_history_unknown": 0,
}

# ---------------- Convert to Model Input ----------------
# Arrange input according to training columns
input_data = [sample.get(col, 0) for col in columns]
arr = np.array(input_data).reshape(1, -1)
arr_scaled = scaler.transform(arr)

# ---------------- Prediction ----------------
pred = model.predict(arr_scaled)[0]
proba = model.predict_proba(arr_scaled)[0][1]

print("Prediction (0 = No Diabetes, 1 = Diabetes):", pred)
print("Probability of Diabetes:", round(proba, 3))
