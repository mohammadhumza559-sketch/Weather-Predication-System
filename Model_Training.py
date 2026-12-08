
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load cleaned dataset
df = pd.read_csv("Datasets/weather_clean.csv")

df["date"] = pd.to_datetime(df["date"], utc=True)

# Sort data city-wise and date-wise
df = df.sort_values(["city", "date"]).copy()

# Create previous-record weather features
weather_columns = ["temp_max", "temp_min", "rain", "solar_radiation"]

for column in weather_columns:
    df["previous_" + column] = df.groupby("city")[column].shift(1)

# Create date features
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day
df["dayofyear"] = df["date"].dt.day_of_year

# Remove rows without previous weather records
df = df.dropna()

# Select input features and target
features = [
    "city", "year", "month", "day", "dayofyear",
    "previous_temp_max", "previous_temp_min",
    "previous_rain", "previous_solar_radiation"
]

X = df[features]
y = df["temp_max"]

# Chronological 80/20 split
df = df.sort_values("date")
X = X.loc[df.index]
y = y.loc[df.index]

split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]
y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# Prepare categorical and numeric features
preprocessor = ColumnTransformer([
    ("city", OneHotEncoder(handle_unknown="ignore"), ["city"])
], remainder="passthrough")

# Models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
}

os.makedirs("Models", exist_ok=True)

best_score = float("inf")
best_model = None

# Train and evaluate
for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    print("\nModel:", name)
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 2))

    if mae < best_score:
        best_score = mae
        best_model = pipeline

# Save best model
joblib.dump(best_model, "Models/weather_model.pkl")

print("\nModel Training Completed!")
print("Best model saved in Models/weather_model.pkl")



