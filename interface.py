import streamlit as st
import numpy as np
import pandas as pd
import kagglehub
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from kagglehub import KaggleDatasetAdapter

# ==============================================================================
# 1. Cached Data Loading and Model Training (Runs only once)
# ==============================================================================

# Define the expected columns after one-hot encoding for consistent input structure
EXPECTED_COLUMNS = [
    'age', 'hypertension', 'heart_disease', 'bmi', 'HbA1c_level', 'blood_glucose_level', 
    'gender_Female', 'gender_Male', 
    'smoking_history_No Info', 'smoking_history_current', 'smoking_history_ever', 
    'smoking_history_former', 'smoking_history_never', 'smoking_history_not current'
]
TARGET_COLUMN = 'diabetes'

@st.cache_resource
def load_and_train_model():
    """Fetches the dataset, preprocesses it, and trains the model."""
    st.info("Loading dataset and training model. This runs only once.")

    # A. Data Fetching via KaggleHub (Handles previous file/permission errors)
    try:
        data = kagglehub.dataset_load(
            "iammustafatz/diabetes-prediction-dataset",
            dataset_adapter=KaggleDatasetAdapter.PANDAS,
            file_name="diabetes_prediction_dataset.csv",
            pandas_kwargs={'engine': 'python', 'on_bad_lines': 'skip'}
        )
    except Exception as e:
        st.error(f"Error fetching data from KaggleHub: {e}")
        st.error("Please verify your internet connection or try installing 'pip install kagglehub[pandas-datasets]'.")
        return None, None, None

    # B. Preprocessing
    # Separate features (X) and target (y)
    X = data.drop(TARGET_COLUMN, axis=1)
    y = data[TARGET_COLUMN]

    # Handle categorical features using one-hot encoding
    X = pd.get_dummies(X, columns=['gender', 'smoking_history'], drop_first=False)

    # Ensure all expected columns are present, fill missing dummies with 0
    missing_cols = set(EXPECTED_COLUMNS) - set(X.columns)
    for c in missing_cols:
        X[c] = 0
    
    # Keep only the expected columns in the correct order
    X = X[EXPECTED_COLUMNS]


    # C. Scaling (StandardScaler)
    scaler = StandardScaler()
    # Fit and transform the training data
    X_scaled = scaler.fit_transform(X)

    # D. Train Model (Using the whole dataset for training in the app)
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_scaled, y)

    st.success("Model trained successfully!")
    return model, scaler, X.columns.tolist()

# Load the resources
model, scaler, feature_cols = load_and_train_model()

# ==============================================================================
# 2. Prediction Function
# ==============================================================================

def predict_diabetes(inputs, model, scaler, feature_cols):
    """Takes user inputs, prepares them, and returns a prediction."""
    # Convert inputs to a DataFrame
    input_df = pd.DataFrame([inputs])

    # Convert categorical inputs to the one-hot encoded format expected by the model
    input_df = pd.get_dummies(input_df, columns=['gender', 'smoking_history'], drop_first=False)

    # Reindex the input DataFrame to match the training columns exactly
    # Fill any missing expected dummy columns with 0
    missing_cols = set(feature_cols) - set(input_df.columns)
    for c in missing_cols:
        input_df[c] = 0
    
    # Select and order columns as the model expects
    input_df = input_df[feature_cols]

    # Scale the numerical features using the fitted scaler
    input_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_scaled)
    # Get probability for risk score
    probability = model.predict_proba(input_scaled)[0][1] # Probability of class 1 (Diabetic)
    
    return prediction[0], probability

# ==============================================================================
# 3. Streamlit User Interface
# ==============================================================================

st.set_page_config(page_title="Diabetes Prediction App", layout="centered")

st.markdown("""
    <div style="text-align: center; padding: 10px; border-radius: 10px; background-color: #F0F2F6;">
        <h1 style="color: #0E1117;">🩺 Diabetes Risk Predictor (Logistic Regression)</h1>
        <p style="font-size: 16px;">
            Input the patient's data below to predict the likelihood of diabetes.
        </p>
    </div>
    <br>
""", unsafe_allow_html=True)

if model:
    # --- Input Fields ---
    with st.form("prediction_form"):
        st.subheader("Patient Health Metrics")
        
        # Row 1: Age, BMI
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age (Years)", min_value=1, max_value=100, value=35)
        with col2:
            bmi = st.number_input("BMI (kg/m²)", min_value=10.0, max_value=70.0, value=25.0, step=0.1)

        # Row 2: HbA1c, Blood Glucose
        col3, col4 = st.columns(2)
        with col3:
            hba1c = st.number_input("HbA1c Level (%)", min_value=3.5, max_value=9.0, value=5.5, step=0.1, help="Glycated hemoglobin percentage (4.0-5.6 is normal).")
        with col4:
            glucose = st.number_input("Blood Glucose Level (mg/dL)", min_value=50, max_value=300, value=120, help="Fasting/Random Glucose Level (70-100 is normal).")

        # Row 3: Binary/Categorical Inputs
        st.subheader("Health History")
        
        col5, col6, col7 = st.columns(3)
        with col5:
            hypertension = st.selectbox("Hypertension", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No", help="Has the patient been diagnosed with Hypertension?")
        with col6:
            heart_disease = st.selectbox("Heart Disease", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No", help="Has the patient been diagnosed with Heart Disease?")
        with col7:
            gender = st.selectbox("Gender", options=['Female', 'Male', 'Other'])
            
        # Row 4: Smoking History
        smoking_history = st.selectbox(
            "Smoking History", 
            options=['never', 'former', 'current', 'ever', 'not current', 'No Info']
        )
        
        # Prediction Button
        st.markdown("<br>", unsafe_allow_html=True)
        submitted = st.form_submit_button("Predict Diabetes Risk", type="primary")

    if submitted:
        # 4. Process Inputs and Predict
        inputs = {
            'gender': gender,
            'age': age,
            'hypertension': hypertension,
            'heart_disease': heart_disease,
            'smoking_history': smoking_history,
            'bmi': bmi,
            'HbA1c_level': hba1c,
            'blood_glucose_level': glucose
        }
        
        # Get prediction and risk score
        prediction, probability = predict_diabetes(inputs, model, scaler, feature_cols)
        
        risk_percentage = probability * 100
        
        st.markdown("---")
        
        if prediction == 1:
            st.error(f"## High Risk: Diabetic")
            st.markdown(f"The model predicts the patient is **Diabetic** with a risk probability of **{risk_percentage:.1f}%**.")
            st.markdown("It is recommended to consult a medical professional for further diagnosis.")
        else:
            st.balloons()
            st.success(f"## Low Risk: Non-Diabetic")
            st.markdown(f"The model predicts the patient is **Non-Diabetic** with a risk probability of **{risk_percentage:.1f}%**.")
            st.markdown("Continue monitoring health indicators.")
            
        # Optional: Show a risk bar
        st.progress(probability, text="Predicted Risk Level")
        
else:
    st.warning("Model could not be loaded. Please check the terminal for data fetching errors.")
