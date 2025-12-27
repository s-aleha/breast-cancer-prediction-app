import streamlit as st
import pickle
import numpy as np

# Load model and scaler
with open("knn_bc_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

st.title("Breast Cancer Prediction (KNN)")

st.write("""
Enter the features of a breast tumor to predict whether it is **Malignant** or **Benign**.
""")

# Feature names (as in your dataset)
features = [
    'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean',
    'compactness_mean', 'concavity_mean', 'concave points_mean', 'symmetry_mean', 'fractal_dimension_mean',
    'radius_se', 'texture_se', 'perimeter_se', 'area_se', 'smoothness_se',
    'compactness_se', 'concavity_se', 'concave points_se', 'symmetry_se', 'fractal_dimension_se',
    'radius_worst', 'texture_worst', 'perimeter_worst', 'area_worst', 'smoothness_worst',
    'compactness_worst', 'concavity_worst', 'concave points_worst', 'symmetry_worst', 'fractal_dimension_worst'
]

# Take input from user
input_data = []
for feature in features:
    val = st.number_input(f"{feature}", value=0.0, format="%.4f")
    input_data.append(val)

if st.button("Predict"):
    input_array = np.array(input_data).reshape(1, -1)
    input_scaled = scaler.transform(input_array)
    prediction = model.predict(input_scaled)[0]

    result = "Malignant" if prediction == 1 else "Benign"
    st.success(f"The predicted tumor type is: **{result}**")
