
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os

# Load cleaned dataset

df = pd.read_csv("Datasets/weather_clean.csv")

df["date"] = pd.to_datetime(df["date"], utc=True)
df = df.sort_values(["city", "date"]).copy()

# Create previous weather features
weather_columns = ["temp_max", "temp_min", "rain", "solar_radiation"]

for column in weather_columns:
    df["previous_" + column] = df.groupby("city")[column].shift(1)

# Create date features
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day
df["dayofyear"] = df["date"].dt.day_of_year

df = df.dropna()

# Select features
features = [
    "city", "year", "month", "day", "dayofyear",
    "previous_temp_max", "previous_temp_min",
    "previous_rain", "previous_solar_radiation"
]

X = df[features]
y = df["temp_max"]

# Use last 20% records for testing
split_index = int(len(df) * 0.80)

X_test = X.iloc[split_index:]
y_test = y.iloc[split_index:]

# Load trained model
model = joblib.load("Models/weather_model.pkl")

# Make predictions
predictions = model.predict(X_test)

# Compare actual and predicted values
results = pd.DataFrame({
    "Actual Temperature": y_test.values,
    "Predicted Temperature": predictions
})

print("\nActual vs Predicted Temperature:")
print(results.head(10))

# Calculate error
mae = abs(y_test.values - predictions).mean()

print("\nMean Absolute Error:", round(mae, 2))

# Create graph folder
os.makedirs("Graph", exist_ok=True)

# Plot comparison
plt.figure(figsize=(10, 5))
plt.plot(y_test.values[:100], label="Actual Temperature")
plt.plot(predictions[:100], label="Predicted Temperature")

plt.title("Actual vs Predicted Temperature")
plt.xlabel("Test Records")
plt.ylabel("Temperature")
plt.legend()
plt.tight_layout()

plt.savefig("Graph/actual_vs_predicted.png")
plt.close()

print("\nEvaluation Completed Successfully!")
print("Graph saved: Graph/actual_vs_predicted.png")
