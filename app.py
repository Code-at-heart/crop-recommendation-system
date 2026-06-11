import streamlit as st
import pandas as pd
import pickle

# 1. Page Configuration
st.set_page_config(page_title="Crop Recommender", page_icon="🌱", layout="centered")

# 2. Load the saved AI model
@st.cache_resource # This makes the app load the model only once, making it super fast!
def load_model():
    with open('crop_model.pkl', 'rb') as file:
        return pickle.load(file)

model = load_model()

# 3. Build the UI
st.title("🌱 Crop Recommendation Expert System")
st.write("Enter the soil and weather metrics below to get the best crop recommendation.")

# Create two columns to make the form look nice
col1, col2 = st.columns(2)

with col1:
    st.subheader("🧪 Soil Metrics")
    N = st.number_input("Nitrogen (N)", min_value=0.0, max_value=150.0, value=90.0, step=1.0)
    P = st.number_input("Phosphorous (P)", min_value=0.0, max_value=150.0, value=42.0, step=1.0)
    K = st.number_input("Potassium (K)", min_value=0.0, max_value=250.0, value=43.0, step=1.0)
    ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5, step=0.1)

with col2:
    st.subheader("🌦️ Weather Metrics")
    temp = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, value=20.8, step=0.1)
    humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=82.0, step=1.0)
    rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=350.0, value=202.9, step=0.1)

# 4. The Predict Button
st.markdown("---")
if st.button("🔍 Recommend Crop", use_container_width=True):
    
    # Format the data
    user_data = pd.DataFrame([[N, P, K, temp, humidity, ph, rainfall]], 
                             columns=['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall'])
    
    # Make prediction
    prediction = model.predict(user_data)
    
    # Show the result with a nice success banner
    st.success(f"### The Expert System recommends planting: **{prediction[0].upper()}**")
    st.balloons() # Adds a fun animation when it predicts!