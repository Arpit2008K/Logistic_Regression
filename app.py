import streamlit as st
import pandas as pd
import joblib

model=joblib.load("heart_model.pkl")
columns=joblib.load("columns.pkl")

st.title("Heart Disease Predction")
age = st.number_input("Age", min_value=1, max_value=120, value=40)
resting_bp = st.number_input("Resting Blood Pressure", min_value=0, value=120)
cholesterol = st.number_input("Cholesterol", min_value=0, value=200)
fasting_bs = st.number_input("Fasting Blood Sugar", min_value=0, max_value=1, value=0)
max_hr = st.number_input("Maximum Heart Rate", min_value=60, max_value=250, value=150)
oldpeak = st.number_input("Oldpeak", min_value=0.0, max_value=10.0, value=0.0)
sex = st.selectbox("Sex", ["M", "F"])

chest_pain = st.selectbox(
    "Chest Pain Type",
    ["ATA", "NAP", "ASY", "TA"]
)

resting_ecg = st.selectbox(
    "Resting ECG",
    ["Normal", "ST", "LVH"]
)

exercise_angina = st.selectbox(
    "Exercise Angina",
    ["N", "Y"]
)

st_slope = st.selectbox(
    "ST Slope",
    ["Up", "Flat", "Down"]
)
if st.button("Predict"):

    # Create DataFrame
    input_data = pd.DataFrame({
        "Age": [age],
        "Sex": [sex],
        "ChestPainType": [chest_pain],
        "RestingBP": [resting_bp],
        "Cholesterol": [cholesterol],
        "FastingBS": [fasting_bs],
        "RestingECG": [resting_ecg],
        "MaxHR": [max_hr],
        "ExerciseAngina": [exercise_angina],
        "Oldpeak": [oldpeak],
        "ST_Slope": [st_slope]
    })

    
    input_data = pd.get_dummies(input_data)

    input_data = input_data.reindex(columns=columns, fill_value=0)

    
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("Heart Disease: Yes")
    else:
        st.success("Heart Disease: No")
