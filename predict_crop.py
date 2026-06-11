import pickle
import pandas as pd

# 1. Load the saved AI model
with open('crop_model.pkl', 'rb') as file:
    model = pickle.load(file)

print("\n🌱 Welcome to the Crop Recommendation Expert System 🌱")
print("Please enter the soil and weather conditions below:\n")

# 2. Ask the user for the 7 required inputs
try:
    N = float(input("Enter Nitrogen (N) content (e.g., 90): "))
    P = float(input("Enter Phosphorous (P) content (e.g., 42): "))
    K = float(input("Enter Potassium (K) content (e.g., 43): "))
    temp = float(input("Enter Temperature in Celsius (e.g., 20.8): "))
    humidity = float(input("Enter Humidity % (e.g., 82.0): "))
    ph = float(input("Enter Soil pH (e.g., 6.5): "))
    rainfall = float(input("Enter Rainfall in mm (e.g., 202.9): "))

    # 3. Format the data WITH the column name tags to keep the AI happy
    user_data = pd.DataFrame([[N, P, K, temp, humidity, ph, rainfall]], 
                             columns=['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall'])

    # 4. Make the prediction!
    prediction = model.predict(user_data)

    print("\n=====================================================")
    print(f"✅ The Expert System recommends planting: {prediction[0].upper()}")
    print("=====================================================\n")

except ValueError:
    print("\n❌ Error: Please enter valid numbers only.")