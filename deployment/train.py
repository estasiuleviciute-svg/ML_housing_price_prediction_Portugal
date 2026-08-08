"""
Production training script for the Portugal house price model.

Loads the raw listings CSV, applies the same cleaning/scoping pipeline
used in the analysis notebook, trains the final tuned XGBoost model, and
serializes the fitted pipeline (preprocessing + model) to disk.

Usage:
    python train.py --data ../data/portugal_listings.csv --params best_params.json --out models/xgboost_price_model.pkl
"""

import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.pipeline import Pipeline

from preprocessing import (
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET_COL,
    apply_scoping,
    build_preprocessor,
    clean_data,
)


def load_best_params(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def main(data_path: str, params_path: str, output_path: str):
    print(f"Loading raw data from {data_path} ...")
    df = pd.read_csv(data_path, low_memory=False)
    print(f"Raw shape: {df.shape}")

    print("Cleaning data ...")
    df = clean_data(df)
    print(f"Shape after cleaning: {df.shape}")

    print("Applying dataset scoping ...")
    df = apply_scoping(df)
    print(f"Shape after scoping: {df.shape}")

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BOOLEAN_FEATURES
    X = df[feature_cols]
    y = np.log(df[TARGET_COL])  # model predicts log(price)

    print(f"Loading tuned hyperparameters from {params_path} ...")
    best_params = load_best_params(params_path)
    print(best_params)

    preprocessor = build_preprocessor(NUMERIC_FEATURES, BOOLEAN_FEATURES, CATEGORICAL_FEATURES)
    model = xgb.XGBRegressor(**best_params, random_state=RANDOM_STATE)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", model),
    ])

    print("Training final model on full cleaned dataset ...")
    pipeline.fit(X, y)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    joblib.dump(pipeline, output_path)
    print(f"Model saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the Portugal house price model.")
    parser.add_argument("--data", default="../data/portugal_listings.csv", help="Path to raw listings CSV")
    parser.add_argument("--params", default="best_params.json", help="Path to tuned hyperparameters JSON")
    parser.add_argument("--out", default="models/xgboost_price_model.pkl", help="Output path for the serialized model")
    args = parser.parse_args()

    main(args.data, args.params, args.out)
