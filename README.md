# 🌱 Smart Crop Recommendation System

## Overview
This system uses a **Random Forest ML model (99.55% Accuracy)** to recommend the best crop based on soil and weather conditions[cite: 1].

## Project Structure
- `app1.py`: The Streamlit web application with two tabs (**Crop Recommender** and **ML Model Analytics**)[cite: 1].
- `Model_Analysis.ipynb`: Jupyter Notebook that loads the dataset, benchmarks 6 classification models using Stratified 80/20 splitting and 5-Fold Cross Validation, saves `model_comparison.csv`, generates `confusion_matrix.png`, and exports `crop_model.pkl`[cite: 1, 4].
- `crop_model.pkl`: The saved Random Forest model used by `app1.py` to generate crop predictions[cite: 1, 3, 4].
- `model_comparison.csv`: Benchmark results table comparing all 6 evaluated algorithms[cite: 1, 4].
- `confusion_matrix.png`: Random Forest confusion matrix (99.55% Test Accuracy)[cite: 1, 2].
- `Crop_recommendation.csv`: The dataset containing 2,200 samples across 22 crops used for training and calculating ideal soil averages[cite: 1, 4].

## Features in `app1.py`
### 1. Crop Recommender Tab
- **Top-3 Suitable Crops:** Displays the top recommended crop along with confidence percentages for up to the top 3 suitable crops[cite: 1].
- **Soil Gap Analysis:** Compares your entered Nitrogen (N), Phosphorous (P), Potassium (K), and Soil pH against the ideal average for the recommended crop and calculates the difference[cite: 1].

### 2. ML Model Analytics Tab
- **Model Comparison Table:** Displays the benchmark metrics loaded from `model_comparison.csv`[cite: 1].
- **Model Evaluation:** Displays the saved `confusion_matrix.png`[cite: 1].

## Parameters Analyzed
- **Soil Metrics:** Nitrogen (N) `[kg/ha]`, Phosphorous (P) `[kg/ha]`, Potassium (K) `[kg/ha]`, and Soil pH[cite: 1].
- **Weather Metrics:** Temperature (`°C`), Humidity (`%`), and Rainfall (`mm`)[cite: 1].

## Model Comparison Results
| Model | Test Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | 5-Fold CV Mean (%) | 5-Fold CV Std (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 99.55 | 99.57 | 99.55 | 99.55 | 99.55 | 0.32 |
| Gaussian Naive Bayes | 99.55 | 99.59 | 99.55 | 99.54 | 99.45 | 0.18 |
| Decision Tree | 97.95 | 98.06 | 97.95 | 97.94 | 98.77 | 0.68 |
| SVM (RBF Kernel) | 98.41 | 98.56 | 98.41 | 98.40 | 98.36 | 0.44 |
| KNN (k=5) | 97.95 | 98.04 | 97.95 | 97.93 | 97.14 | 0.68 |
| Logistic Regression | 97.27 | 97.40 | 97.27 | 97.25 | 97.09 | 0.22 |[cite: 4]

## Installation & Execution

### 1. Prerequisites
Install the required Python libraries:

    pip install streamlit pandas numpy scikit-learn matplotlib seaborn

### 2. Run the Notebook (Optional)
To regenerate `model_comparison.csv`, `confusion_matrix.png`, and `crop_model.pkl`, run all cells in[cite: 4]:

    Model_Analysis.ipynb

### 3. Launch the Streamlit App
Run the web application:

    streamlit run app1.py
