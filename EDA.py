
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load cleaned dataset
df = pd.read_csv("Datasets/weather_clean.csv")

# Create Graph folder
os.makedirs("Graph", exist_ok=True)

# Convert date column
df["date"] = pd.to_datetime(df["date"])

# 1. Temperature Analysis
plt.figure(figsize=(10, 5))
plt.plot(df["date"][:100], df["temp_max"][:100], label="Maximum Temperature")
plt.plot(df["date"][:100], df["temp_min"][:100], label="Minimum Temperature")
plt.title("Temperature Analysis")
plt.xlabel("Date")
plt.ylabel("Temperature")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("Graph/temperature.png")
plt.close()

# 2. Rainfall Analysis
plt.figure(figsize=(10, 5))
plt.hist(df["rain"], bins=30)
plt.title("Rainfall Distribution")
plt.xlabel("Rainfall")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("Graph/rainfall.png")
plt.close()

# 3. City-wise Temperature
city_temp = df.groupby("city")["temp_max"].mean().sort_values()

plt.figure(figsize=(10, 6))
city_temp.plot(kind="bar")
plt.title("Average Maximum Temperature by City")
plt.xlabel("City")
plt.ylabel("Average Temperature")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("Graph/city_temperature.png")
plt.close()

# 4. Solar Radiation Analysis
plt.figure(figsize=(10, 5))
plt.hist(df["solar_radiation"], bins=30)
plt.title("Solar Radiation Distribution")
plt.xlabel("Solar Radiation")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("Graph/solar_radiation.png")
plt.close()

# 5. Correlation Heatmap
plt.figure(figsize=(8, 5))
sns.heatmap(
    df[["temp_max", "temp_min", "rain", "solar_radiation"]].corr(),
    annot=True,
    cmap="coolwarm"
)
plt.title("Weather Data Correlation")
plt.tight_layout()
plt.savefig("Graph/correlation_heatmap.png")
plt.close()

print("EDA Analysis Completed Successfully!")
print("All graphs saved in Graph folder.")
