# Crop Recommendation Expert System

## Overview
This project is a Machine Learning-based expert system designed to recommend the optimal crop for cultivation based on specific soil and environmental parameters. By analyzing key agricultural data, the predictive model assists in precision farming and yield optimization.

## Project Structure
The application architecture is modularized into three core Python scripts for clean execution and maintainability:

* `train_model.py`: Handles data ingestion, preprocessing, and the training of the machine learning model using the historical dataset. 
* `predict_crop.py`: Contains the core prediction logic, loading the trained model and processing new input parameters to output a recommendation.
* `app.py`: The main Streamlit web application interface that bridges the predictive logic with user inputs, allowing for a seamless, interactive user experience.
* `Crop_recommendation.csv`: The foundational dataset containing the soil and climate metrics used to train the algorithm.

## Environmental Parameters Analyzed
The model processes the following features to determine the best crop classification:
* **Soil Nutrients:** Nitrogen (N), Phosphorus (P), and Potassium (K) ratios.
* **Climate Metrics:** Temperature and Relative Humidity.
* **Soil Chemistry:** pH levels.
* **Water Availability:** Rainfall measurements.

## Installation & Execution

### 1. Prerequisites
Ensure you have Python installed on your system. You will need standard data science libraries and Streamlit to run the application. Install them via pip:

    pip install pandas numpy scikit-learn streamlit

### 2. Training the Model
Before running the application, you must train the machine learning model using the provided dataset. Execute the training script in your terminal:

    python train_model.py

### 3. Launching the System
Once the model is trained, start the local web application:

    streamlit run app.py
