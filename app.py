from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import joblib

model = joblib.load("weather_model.joblib")
scaler = joblib.load("scaler.joblib")

app = FastAPI(title="Weather Prediction API")

class WeatherInput(BaseModel):
    temperature: float
    humidity: float
    wind_speed: float
    pressure: float

@app.get("/")
def home():
    return {"message": "Weather Prediction API is running"}

@app.post("/predict")
def predict_weather(data: WeatherInput):
    input_data = np.array([[ 
        data.temperature,
        data.humidity,
        data.wind_speed,
        data.pressure
    ]])

    scaled_data = scaler.transform(input_data)

    prediction = model.predict(scaled_data)

    return {
        "prediction": prediction[0]
    }