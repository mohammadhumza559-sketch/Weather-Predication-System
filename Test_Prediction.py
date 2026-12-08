
import pandas as pd
import joblib

# Load trained model
model = joblib.load("Models/weather_model.pkl")

# Sample input
sample = pd.DataFrame([{
    "city": "Karachi",
    "year": 2026,
    "month": 12,
    "day": 4,
    "dayofyear": 338,
    "previous_temp_max": 28.0,
    "previous_temp_min": 20.0,
    "previous_rain": 0.0,
    "previous_solar_radiation": 15.0
}])

# Prediction
prediction = model.predict(sample)

print("WEATHER PREDICTION")
print("----------------------")
print("City: Karachi")
print("Predicted Maximum Temperature:",
      round(prediction[0], 2), "°C")
