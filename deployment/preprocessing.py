"""
Shared preprocessing logic for the Portugal house price model.
Mirrors the cleaning, scoping, and feature engineering performed in the
analysis notebook (notebook/house_price_prediction.ipynb), so that training
(train.py) and serving (app.py) both apply identical transformations.
"""

import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Ordinal encoding maps (single source of truth, matches the notebook)
# ---------------------------------------------------------------------------
ENERGY_ORDER = {
    "NC": 0, "G": 1, "F": 2, "E": 3, "D": 4,
    "C": 5, "B-": 6, "B": 7, "A": 8, "A+": 9,
}
CONSERVATION_ORDER = {
    "Needs renovation": 0, "Reasonable": 1, "Used": 2,
    "Good condition": 3, "Like new": 4, "New": 5,
}

# Final feature lists used by the model (post-cleaning/scoping)
NUMERIC_FEATURES = [
    "num_bathrooms", "parking", "construction_year", "total_rooms",
    "num_bedrooms", "num_wc", "living_area", "lot_size", "built_area",
    "floor_numeric", "energy_certificate_ordinal", "conservation_status_ordinal",
]
CATEGORICAL_FEATURES = ["property_type", "district"]
BOOLEAN_FEATURES = ["garage", "elevator", "electric_car_charging"]
TARGET_COL = "price"

RENAME_MAP = {
    "Price": "price", "District": "district", "City": "city", "Town": "town",
    "Type": "property_type", "EnergyCertificate": "energy_certificate",
    "Floor": "floor", "NumberOfBathrooms": "num_bathrooms", "Parking": "parking",
    "TotalArea": "total_area", "ConstructionYear": "construction_year",
    "EnergyEfficiencyLevel": "energy_efficiency_level", "PublishDate": "publish_date",
    "Garage": "garage", "Elevator": "elevator",
    "ElectricCarsCharging": "electric_car_charging", "TotalRooms": "total_rooms",
    "NumberOfBedrooms": "num_bedrooms", "NumberOfWC": "num_wc",
    "ConservationStatus": "conservation_status", "LivingArea": "living_area",
    "LotSize": "lot_size", "BuiltArea": "built_area",
}

NON_NEGATIVE_COLS = [
    "num_bathrooms", "total_area", "num_wc", "built_area",
    "total_rooms", "num_bedrooms", "lot_size", "living_area",
]

SANITY_CAPS = {
    "total_area": 10000, "living_area": 4000, "lot_size": 200000,
    "built_area": 2000, "num_bathrooms": 15, "num_wc": 15,
    "total_rooms": 30, "num_bedrooms": 20,
}


def extract_floor_number(val):
    """Parse the raw `Floor` string column into a numeric floor level."""
    if pd.isna(val):
        return np.nan
    val = str(val)
    if val == "Ground Floor":
        return 0.0
    if val in ["Basement Level", "Basement"]:
        return -1.0
    if val == "Above 10th Floor":
        return 11.0
    if val in ["Duplex", "Triplex", "Top Floor", "Attic", "Service Floor", "Mezzanine"]:
        return np.nan
    match = re.search(r"\d+", val)
    return float(match.group()) if match else np.nan


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies the full cleaning pipeline to a raw dataframe (matches
    notebook Section: Data Cleaning). Expects the raw column names
    as they appear in the source CSV.
    """
    df = df.copy()
    df.index = range(1, len(df) + 1)
    if df.columns[0].lower().startswith("unnamed"):
        df = df.drop(columns=df.columns[0])

    df = df.rename(columns=RENAME_MAP)

    # Drop rows with missing target
    df = df.dropna(subset=["price"])

    # Drop sub-1000 EUR listings and extreme top-end price outliers
    df = df[df["price"] >= 1000]
    price_cap = df["price"].quantile(0.999)
    df = df[df["price"] <= price_cap]

    # Drop duplicates (ignoring publish_date - same listing republished later)
    duplicate_cols = [c for c in df.columns if c != "publish_date"]
    df = df.drop_duplicates(subset=duplicate_cols)

    # Fix impossible negative values -> treat as missing
    for col in NON_NEGATIVE_COLS:
        df.loc[df[col] < 0, col] = np.nan

    # Cap implausibly large values -> treat as missing
    for col, cap in SANITY_CAPS.items():
        df.loc[df[col] > cap, col] = np.nan

    # Drop redundant energy_efficiency_level column (duplicate of energy_certificate)
    if "energy_efficiency_level" in df.columns:
        df = df.drop(columns=["energy_efficiency_level"])

    # Parse floor into a numeric level, drop the raw string column
    df["floor_numeric"] = df["floor"].apply(extract_floor_number)
    df = df.drop(columns=["floor"])

    return df


def apply_scoping(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies population scoping and ordinal encoding
    (matches notebook Section: Dataset Scoping).
    """
    df = df.copy()
    df = df[df["district"] != "Z - Fora de Portugal"]
    df = df.drop(columns=["total_area"])
    df["energy_certificate_ordinal"] = df["energy_certificate"].map(ENERGY_ORDER)
    df["conservation_status_ordinal"] = df["conservation_status"].map(CONSERVATION_ORDER)
    return df


def build_preprocessor(
    numeric_features=NUMERIC_FEATURES,
    boolean_features=BOOLEAN_FEATURES,
    categorical_features=CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """Builds the ColumnTransformer used for both training and serving."""
    return ColumnTransformer(transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric_features),
        ("bool", SimpleImputer(strategy="most_frequent"), boolean_features),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical_features),
    ])
