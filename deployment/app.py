"""
FastAPI service for the Portugal house price prediction model.

Loads the serialized XGBoost pipeline (preprocessing + model) and exposes:
  - GET  /health   simple liveness check
  - POST /predict  predicts price for a single property listing

Run locally with:
    uvicorn app:app --reload

Then test with:
    curl -X POST "http://localhost:8000/predict" \
         -H "Content-Type: application/json" \
         -d @sample_request.json
"""

from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from preprocessing import (
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    CONSERVATION_ORDER,
    ENERGY_ORDER,
    NUMERIC_FEATURES,
)

MODEL_PATH = "models/xgboost_price_model.pkl"

app = FastAPI(
    title="Portugal House Price Prediction API",
    description="Predicts the asking price of a residential or commercial property listing in Portugal.",
    version="1.0.0",
)

# Load the model once at startup, not per-request
model = joblib.load(MODEL_PATH)


class PropertyFeatures(BaseModel):
    num_bathrooms: float = Field(..., ge=0, description="Number of bathrooms")
    parking: float = Field(..., ge=0, description="Number of parking spaces")
    construction_year: float = Field(..., description="Year the property was built")
    total_rooms: float = Field(..., ge=0, description="Total number of rooms")
    num_bedrooms: float = Field(..., ge=0, description="Number of bedrooms")
    num_wc: float = Field(..., ge=0, description="Number of WCs")
    living_area: Optional[float] = Field(None, ge=0, description="Living area in m2")
    lot_size: Optional[float] = Field(None, ge=0, description="Lot size in m2")
    built_area: Optional[float] = Field(None, ge=0, description="Built area in m2")
    floor_numeric: Optional[float] = Field(None, description="Floor level (0 = ground floor)")
    energy_certificate: str = Field(..., description="Energy certificate rating, e.g. 'A+', 'B', 'NC'")
    conservation_status: str = Field(..., description="Conservation status, e.g. 'New', 'Used'")
    property_type: str = Field(..., description="Property type, e.g. 'Apartment', 'House', 'Land'")
    district: str = Field(..., description="Portuguese district, e.g. 'Lisboa', 'Porto'")
    garage: bool = Field(..., description="Whether the property has a garage")
    elevator: bool = Field(..., description="Whether the building has an elevator")
    electric_car_charging: bool = Field(..., description="Whether electric car charging is available")

    class Config:
        json_schema_extra = {
            "example": {
                "num_bathrooms": 2,
                "parking": 1,
                "construction_year": 2005,
                "total_rooms": 4,
                "num_bedrooms": 3,
                "num_wc": 1,
                "living_area": 120,
                "lot_size": None,
                "built_area": 140,
                "floor_numeric": 2,
                "energy_certificate": "B",
                "conservation_status": "Good condition",
                "property_type": "Apartment",
                "district": "Lisboa",
                "garage": True,
                "elevator": True,
                "electric_car_charging": False,
            }
        }


class PredictionResponse(BaseModel):
    predicted_price: float
    currency: str = "EUR"


def features_to_dataframe(features: PropertyFeatures) -> pd.DataFrame:
    """Converts a validated request into the exact column layout the model pipeline expects."""
    data = features.model_dump()

    # Convert raw ordinal-category strings into the numeric encoding the model was trained on
    energy_certificate_ordinal = ENERGY_ORDER.get(data.pop("energy_certificate"))
    conservation_status_ordinal = CONSERVATION_ORDER.get(data.pop("conservation_status"))

    if energy_certificate_ordinal is None:
        raise HTTPException(status_code=422, detail="Unrecognized energy_certificate value")
    if conservation_status_ordinal is None:
        raise HTTPException(status_code=422, detail="Unrecognized conservation_status value")

    data["energy_certificate_ordinal"] = energy_certificate_ordinal
    data["conservation_status_ordinal"] = conservation_status_ordinal

    row = {col: data.get(col, np.nan) for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES + BOOLEAN_FEATURES}
    return pd.DataFrame([row])


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: PropertyFeatures):
    try:
        X = features_to_dataframe(features)
        log_prediction = model.predict(X)[0]
        predicted_price = float(np.exp(log_prediction))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")

    return PredictionResponse(predicted_price=round(predicted_price, 2))
