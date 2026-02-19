from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import pandas as pd

app = FastAPI(title="Crop Yield Prediction API")

# Load trained model
with open("crop_model.pkl", "rb") as f:
    model = pickle.load(f)

# -----------------------------
# Input Schema
# -----------------------------
class CropData(BaseModel):
    Year: int
    Month: int
    Crop: str
    Region: str
    Temperature: float
    Rainfall: float
    Humidity: float
    Soil_pH: float
    Soil_Nitrogen: float
    Soil_Phosphorus: float
    Soil_Potassium: float
    Fertilizer_Use: float
    Pesticide_Use: float
    Previous_Year_Yield: float
    Sowing_To_Harvest_Days: int

# -----------------------------
# Prediction Endpoint
# -----------------------------
@app.post("/predict")
def predict(data: CropData):
    input_df = pd.DataFrame([data.dict()])
    prediction = model.predict(input_df)
    return {"Predicted_Yield": float(prediction[0])}
