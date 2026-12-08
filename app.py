
import streamlit as st
import pandas as pd
import joblib
import base64

# Page settings
st.set_page_config(
    page_title="Weather Prediction System",
    page_icon="🌦️",
    layout="wide"
)
# Weather Background Image
with open("weather_bg.png", "rb") as image_file:
    encoded = base64.b64encode(image_file.read()).decode()

st.markdown(f"""
<style>
.stApp {{
    background-image: url("data:image/png;base64,{encoded}");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}}

[data-testid="stHeader"] {{
    background: transparent;
}}

[data-testid="stAppViewContainer"] {{
    background: rgba(255, 255, 255, 0.15);
}}
</style>
""", unsafe_allow_html=True)
# Load trained model
model = joblib.load("Models/weather_model.pkl")

# Load dataset for city names
df = pd.read_csv("Datasets/weather_clean.csv")

cities = sorted(df["city"].dropna().unique())

# App heading
st.title("🌦️ Weather and Climate Prediction System")

st.write(
    "Predict maximum temperature using Machine Learning."
)

st.divider()

# User inputs
st.subheader("Enter Weather Information")

city = st.selectbox("Select City", cities)

date = st.date_input("Select Prediction Date")

st.subheader("Previous Weather Information")

temp_max = st.number_input(
    "Previous Maximum Temperature",
    value=25.0
)

temp_min = st.number_input(
    "Previous Minimum Temperature",
    value=15.0
)

rain = st.number_input(
    "Previous Rainfall",
    min_value=0.0,
    value=0.0
)

solar = st.number_input(
    "Previous Solar Radiation",
    min_value=0.0,
    value=100.0
)

# Prediction button
if st.button("Predict Temperature"):

    input_data = pd.DataFrame([{
        "city": city,
        "year": date.year,
        "month": date.month,
        "day": date.day,
        "dayofyear": date.timetuple().tm_yday,
        "previous_temp_max": temp_max,
        "previous_temp_min": temp_min,
        "previous_rain": rain,
        "previous_solar_radiation": solar
    }])

    prediction = model.predict(input_data)

    st.success(
        f"Predicted Maximum Temperature: {prediction[0]:.2f}"
    )

    st.info(
        "This is an ML-based estimate, not a guaranteed weather forecast."
    )

# CITY COMPARISON
st.divider()
st.title("🏙️ City Weather Comparison")

st.write("Compare weather conditions between different cities.")

# Select cities
all_cities = sorted(df["city"].dropna().unique())

selected_cities = st.multiselect(
    "Select Cities to Compare",
    all_cities,
    default=["Karachi", "Lahore", "Islamabad"]
)

if selected_cities:

    city_comparison = df[df["city"].isin(selected_cities)]

    # Average weather data
    comparison = city_comparison.groupby("city").agg({
        "temp_max": "mean",
        "temp_min": "mean",
        "rain": "mean",
        "solar_radiation": "mean"
    }).reset_index()

    st.subheader("🌡️ Average Maximum Temperature")

    st.bar_chart(
        comparison.set_index("city")["temp_max"]
    )

    st.subheader("🌧️ Average Rainfall")

    st.bar_chart(
        comparison.set_index("city")["rain"]
    )

    st.subheader("☀️ Average Solar Radiation")

    st.bar_chart(
        comparison.set_index("city")["solar_radiation"]
    )

    st.subheader("📊 City Comparison Table")

    st.dataframe(comparison, use_container_width=True)


# CITY WEATHER RANKING
st.divider()
st.title("🏆 City Weather Ranking")

if selected_cities:

    ranking = comparison.copy()

    hottest = ranking.loc[ranking["temp_max"].idxmax()]
    coolest = ranking.loc[ranking["temp_max"].idxmin()]
    rainiest = ranking.loc[ranking["rain"].idxmax()]

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "🔥 Hottest City",
            hottest["city"],
            f'{hottest["temp_max"]:.2f} °C'
        )

    with col2:
        st.metric(
            "❄️ Coolest City",
            coolest["city"],
            f'{coolest["temp_max"]:.2f} °C'
        )

    with col3:
        st.metric(
            "🌧️ Highest Rainfall",
            rainiest["city"],
            f'{rainiest["rain"]:.2f}'
        )

    st.subheader("🌡️ Temperature Ranking")

    ranking = ranking.sort_values(
        by="temp_max",
        ascending=False
    )

    st.dataframe(
        ranking[["city", "temp_max", "temp_min", "rain"]],
        use_container_width=True
    )

# MONTHLY WEATHER ANALYSIS
st.divider()
st.title("📅 Monthly Weather Analysis")

if selected_cities:

    monthly_data = df[df["city"].isin(selected_cities)].copy()

    monthly_data["date"] = pd.to_datetime(
        monthly_data["date"],
        errors="coerce"
    )

    monthly_data = monthly_data.dropna(subset=["date"])

    monthly_data["Month"] = monthly_data["date"].dt.month

    monthly_analysis = monthly_data.groupby("Month").agg({
        "temp_max": "mean",
        "temp_min": "mean",
        "rain": "mean"
    }).reindex(range(1, 13))

    month_names = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
    ]

    monthly_analysis.index = month_names

    st.subheader("🌡️ Monthly Average Temperature")

    st.line_chart(
        monthly_analysis[["temp_max", "temp_min"]]
    )

    st.subheader("🌧️ Monthly Average Rainfall")

    st.bar_chart(monthly_analysis["rain"])

    st.subheader("📊 Monthly Analysis Table")

    st.dataframe(
        monthly_analysis,
        use_container_width=True
    )

# YEAR-WISE CLIMATE CHANGE ANALYSIS
st.divider()
st.title("🌍 Year-wise Climate Change Analysis")

if selected_cities:

    yearly_data = df[df["city"].isin(selected_cities)].copy()

    yearly_data["date"] = pd.to_datetime(
        yearly_data["date"],
        errors="coerce"
    )

    yearly_data = yearly_data.dropna(subset=["date"])
    yearly_data["Year"] = yearly_data["date"].dt.year

    yearly_analysis = yearly_data.groupby("Year").agg({
        "temp_max": "mean",
        "temp_min": "mean",
        "rain": "sum"
    }).reset_index()

    st.subheader("🌡️ Yearly Average Maximum Temperature")

    st.line_chart(
        yearly_analysis.set_index("Year")["temp_max"]
    )

    st.subheader("🌧️ Yearly Total Rainfall")

    st.bar_chart(
        yearly_analysis.set_index("Year")["rain"]
    )

    st.subheader("📊 Yearly Climate Data")

    st.dataframe(
        yearly_analysis,
        use_container_width=True
    )

    if len(yearly_analysis) >= 2:

        first_year = yearly_analysis.iloc[0]["temp_max"]
        last_year = yearly_analysis.iloc[-1]["temp_max"]

        difference = last_year - first_year

        st.metric(
            "Temperature Difference",
            f"{difference:.2f} °C",
            help="Difference between the first and last available years."
        )
