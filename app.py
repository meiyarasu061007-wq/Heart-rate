import streamlit as st
import pickle
import numpy as np
import os

# -----------------------------
# Streamlit Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Linear Regression Predictor",
    page_icon="📈",
    layout="centered"
)

# -----------------------------
# Model File Name
# -----------------------------
MODEL_PATH = "model.pkl"     # Change to "model (1).pkl" if needed

# -----------------------------
# Load Model
# -----------------------------
@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        st.error(f"❌ Model file '{MODEL_PATH}' not found.")
        st.write("Files found in current folder:")
        st.write(os.listdir())
        st.stop()

    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)

    return model


model = load_model()

# -----------------------------
# App Title
# -----------------------------
st.title("🔮 Model Prediction App")
st.write("Enter the feature values below.")

# -----------------------------
# Number of Features
# -----------------------------
try:
    n_features = model.n_features_in_
except:
    n_features = 8

st.write(f"**Model expects {n_features} input features.**")

# -----------------------------
# User Inputs
# -----------------------------
inputs = []

col1, col2 = st.columns(2)

for i in range(n_features):

    with col1 if i % 2 == 0 else col2:

        value = st.number_input(
            f"Feature {i+1}",
            value=0.0,
            format="%.4f"
        )

        inputs.append(value)

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict"):

    input_array = np.array(inputs).reshape(1, -1)

    try:
        prediction = model.predict(input_array)

        st.success("Prediction Successful")

        st.metric(
            label="Predicted Value",
            value=f"{prediction[0]:,.4f}"
        )

    except Exception as e:

        st.error(f"Prediction Error: {e}")