import streamlit as st
import requests

# -------------------------------
# PAGE TITLE
# -------------------------------
st.title("📦 AI Demand Forecasting System")

st.write("Enter product demand details")

# -------------------------------
# USER INPUTS
# -------------------------------
day = st.number_input("Day", min_value=1, max_value=31, value=1)

month = st.number_input("Month", min_value=1, max_value=12, value=1)

weekday = st.number_input("Weekday (0=Monday)", min_value=0, max_value=6, value=0)

lag_1 = st.number_input("Previous Day Sales", value=100.0)

lag_7 = st.number_input("Sales 7 Days Ago", value=95.0)

rolling_mean_3 = st.number_input("3-Day Rolling Average", value=98.0)

event = st.selectbox(
    "Event / Promotion",
    [0, 1]
)

# -------------------------------
# PREDICT BUTTON
# -------------------------------
if st.button("Predict Demand"):

    url = "http://127.0.0.1:8000/predict"

    payload = {
        "day": day,
        "month": month,
        "weekday": weekday,
        "lag_1": lag_1,
        "lag_7": lag_7,
        "rolling_mean_3": rolling_mean_3,
        "event": event
    }

    response = requests.post(url, json=payload)

    result = response.json()

    st.success(
        f"Predicted Demand: {result['predicted_demand']}"
    )