
import pandas as pd
import os

# Dataset path
DATA_PATH = "weather.csv"

# Read dataset
df = pd.read_csv(DATA_PATH)

print("Original Dataset Shape:", df.shape)

print("\nFirst 5 Records:")
print(df.head())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Remove duplicate records
df = df.drop_duplicates()

# Convert date column
df["date"] = pd.to_datetime(df["date"], errors="coerce")

# Remove invalid dates
df = df.dropna(subset=["date"])

# Remove rows with missing numeric values
numeric_columns = [
    "temp_max",
    "temp_min",
    "rain",
    "solar_radiation"
]

df = df.dropna(subset=numeric_columns)

# Sort dataset
df = df.sort_values(["city", "date"])

# Create output folder
os.makedirs("Datasets", exist_ok=True)

# Save cleaned dataset
df.to_csv("Datasets/weather_clean.csv", index=False)

print("\nCleaned Dataset Shape:", df.shape)
print("\nDataset preprocessing completed!")
print("Clean file saved: Datasets/weather_clean.csv")
