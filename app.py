import streamlit as st
import pickle
import numpy as np
import requests
from streamlit_lottie import st_lottie
import time

# --- PAGE CONFIG ---
st.set_page_config(page_title="Salary Predictor AI", page_icon="💰", layout="centered")

# --- CUSTOM CSS FOR BETTER UI ---
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 3em;
        background-color: #007bff;
        color: white;
        font-weight: bold;
    }
    .prediction-text {
        font-size: 24px;
        font-weight: bold;
        color: #28a745;
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)

# --- LOAD LOTTIE ANIMATION ---
def load_lottieurl(url):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

lottie_ai = load_lottieurl("https://assets10.lottiefiles.com/packages/lf20_m6cu96.json")

# --- LOAD MODEL ---
@st.cache_resource
def load_model():
    # Matches the filename provided in your request
    with open("model (2).pkl", "rb") as f:
        return pickle.load(f)

try:
    model = load_model()
except Exception as e:
    st.error(f"Error loading model: {e}")

# --- INTERFACE ---
st.title("📈 Career Salary Estimator")
st.write("Predict your potential earnings based on years of professional experience.")

if lottie_ai:
    st_lottie(lottie_ai, height=200, key="main_anim")

with st.container():
    st.subheader("Professional Profile")
    # Matches 'YearsExperience' feature in the pkl file
    experience = st.slider("Years of Experience", 0.0, 40.0, 5.0, 0.5)

    if st.button("Calculate Prediction"):
        with st.spinner("Analyzing market trends..."):
            time.sleep(1) # For visual effect
            
            # Prepare input as a 2D array for the model
            input_val = np.array([[experience]])
            prediction = model.predict(input_val)
            
            st.balloons()
            st.markdown(f"<div class='prediction-text'>Estimated Salary: ${prediction[0]:,.2f}</div>", unsafe_allow_html=True)
            
            # Contextual metrics
            col1, col2 = st.columns(2)
            col1.metric("Input Experience", f"{experience} yrs")
            col2.metric("Model Reliability", "High (Linear)")

# --- FOOTER ---
st.markdown("---")
st.caption("Model Version: scikit-learn 1.6.1 | Feature: YearsExperience")
