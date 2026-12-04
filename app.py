import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# 1. Page Configuration
st.set_page_config(page_title="Smart Crop Recommender", page_icon="🌱", layout="wide")

# 2. Cache Data & Models to make the app lightning fast!
@st.cache_resource
def load_model():
    with open('crop_model.pkl', 'rb') as file:
        return pickle.load(file)

@st.cache_data
def load_reference_data():
    # Load dataset to calculate the "Ideal Average" for each crop
    df = pd.read_csv('Crop_recommendation.csv')
    return df.groupby('label').mean()

@st.cache_data
def load_model_metrics():
    # Load the benchmark table we generated in the Jupyter Notebook
    if os.path.exists('model_comparison.csv'):
        return pd.read_csv('model_comparison.csv')
    return None

model = load_model()
ideal_profiles = load_reference_data()
metrics_df = load_model_metrics()

# 3. Main Header
st.title("🌱 Smart Crop Recommendation System")
st.markdown("This system uses a **Random Forest ML model (99.55% Accuracy)** to recommend the best crop based on soil and weather conditions.")

# 4. Create Tabs for UI Organization
tab1, tab2 = st.tabs(["🔍 Crop Recommender", "📊 ML Model Analytics"])

# ==========================================
# TAB 1: THE RECOMMENDER SYSTEM
# ==========================================
with tab1:
    st.write("### Enter your soil and weather parameters:")
    
    # Create columns for inputs
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🧪 Soil Metrics")
        # Agronomic constraints added to min/max values
        N = st.number_input("Nitrogen (N) [kg/ha]", min_value=0.0, max_value=150.0, value=90.0, step=1.0)
        P = st.number_input("Phosphorous (P) [kg/ha]", min_value=0.0, max_value=150.0, value=42.0, step=1.0)
        K = st.number_input("Potassium (K) [kg/ha]", min_value=0.0, max_value=250.0, value=43.0, step=1.0)
        ph = st.number_input("Soil pH", min_value=3.5, max_value=10.0, value=6.5, step=0.1)
        
    with col2:
        st.subheader("🌤️ Weather Metrics")
        temp = st.number_input("Temperature (°C)", min_value=5.0, max_value=50.0, value=20.8, step=0.1)
        humidity = st.number_input("Humidity (%)", min_value=10.0, max_value=100.0, value=82.0, step=1.0)
        rainfall = st.number_input("Rainfall (mm)", min_value=15.0, max_value=350.0, value=202.9, step=0.1)

    st.markdown("---")
    
    # Predict Button
    if st.button("Recommend Crop 🌾", use_container_width=True):
        user_data = pd.DataFrame([[N, P, K, temp, humidity, ph, rainfall]], 
                                 columns=['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall'])
        
        # Get probabilities for Top-3
        probs = model.predict_proba(user_data)[0]
        top3_idx = np.argsort(probs)[::-1][:3]
        top_crop = model.classes_[top3_idx[0]]
        
        # Show Main Prediction
        st.success(f"### 🏆 Recommended Crop: **{top_crop.upper()}** (Confidence: {probs[top3_idx[0]]*100:.1f}%)")
        st.balloons()
        
        # Show Top 3 & Soil Gap Analysis
        res_col1, res_col2 = st.columns(2)
        
        with res_col1:
            st.subheader("📊 Top Suitable Crops")
            
            # Start rank counter
            rank = 1
            for idx in top3_idx:
                conf = probs[idx] * 100
                
                # Only display the crop if the confidence is greater than 0%
                if conf > 0:
                    crop_name = model.classes_[idx].capitalize()
                    st.write(f"**{rank}. {crop_name}** — {conf:.1f}%")
                    st.progress(int(conf))
                    rank += 1
                
        with res_col2:
            st.subheader(f"🧬 Soil Gap Analysis for {top_crop.capitalize()}")
            ideal = ideal_profiles.loc[top_crop]
            
            # Calculate differences (User Input vs Ideal Average)
            comp_df = pd.DataFrame({
                "Metric": ["Nitrogen (N)", "Phosphorous (P)", "Potassium (K)", "Soil pH"],
                "Your Soil": [N, P, K, ph],
                "Ideal Average": [round(ideal['N'], 1), round(ideal['P'], 1), round(ideal['K'], 1), round(ideal['ph'], 2)],
                "Difference": [round(N - ideal['N'], 1), round(P - ideal['P'], 1), round(K - ideal['K'], 1), round(ph - ideal['ph'], 2)]
            })
            
            st.dataframe(comp_df, use_container_width=True, hide_index=True)
            st.info("💡 **Tip:** A negative difference means your soil is lacking that nutrient compared to the ideal average.")

# ==========================================
# TAB 2: ML MODEL ANALYTICS
# ==========================================
with tab2:
    st.header("⚙️ Machine Learning Model Analytics")
    st.write("To ensure the highest accuracy, we benchmarked 6 different classification algorithms using **Stratified 80/20 Splitting** and **5-Fold Cross Validation**.")
    
    if metrics_df is not None:
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)
    else:
        st.warning("model_comparison.csv not found. Please run the Jupyter Notebook first.")
        
    st.markdown("---")
    st.write("### Model Evaluation: Confusion Matrix")
    if os.path.exists("confusion_matrix.png"):
        # Display the image we saved earlier
        st.image("confusion_matrix.png", caption="Random Forest Confusion Matrix (99.55% Test Accuracy)", use_container_width=True)
    else:
        st.info("confusion_matrix.png not found. Run the training script to generate it.")
