from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

# -------------------------------
# LOAD MODEL
# -------------------------------
model = joblib.load("xgboost_model.pkl")

# -------------------------------
# CREATE FASTAPI APP
# -------------------------------
app = FastAPI()

# -------------------------------
# INPUT SCHEMA
# -------------------------------
class DemandInput(BaseModel):
    day: int
    month: int
    weekday: int
    lag_1: float
    lag_7: float
    rolling_mean_3: float
    event: int

# -------------------------------
# HOME ROUTE
# -------------------------------
@app.get("/")
def home():
    return {"message": "Demand Forecasting API Running"}

# -------------------------------
# PREDICTION ROUTE
# -------------------------------
@app.post("/predict")
def predict(data: DemandInput):

    input_data = pd.DataFrame([{
        "day": data.day,
        "month": data.month,
        "weekday": data.weekday,
        "lag_1": data.lag_1,
        "lag_7": data.lag_7,
        "rolling_mean_3": data.rolling_mean_3,
        "event": data.event
    }])

    prediction = model.predict(input_data)[0]

    return {
        "predicted_demand": round(float(prediction), 2)
    }