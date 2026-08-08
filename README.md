# Portugal House Price Prediction

In this project we build and evaluate machine learning models to predict the asking price of residential and commercial real estate listings in Portugal, supported by exploratory data analysis and statistical inference.

## Overview

The project analyses real estate listings scraped from Portuguese real estate websites, on behalf of Portugal Real Estate Brokers, who want a model that can predict the price of a listed property. Using over 170 000 property listings across 28 districts, it works through a full supervised learning workflow - from raw data to a deployed model - to predict the price target (a continuous value, in euros).

The work is structured in several connected parts:

- **Exploratory data analysis** - distributions, price breakdowns by district/property type/condition and correlation analysis to surface patterns driving price.
- **Statistical inference** - formal hypothesis tests with confidence intervals to confirm which relationships between features and price are statistically significant.
- **Machine learning** - baseline screening across eight regression models, hyperparameter tuning via Bayesian optimization, model ensembling, SHAP-based feature importance and final test-set evaluation.
- **Deployment** - the final model is containerized and served via a REST API, deployed to Google Cloud Platform.

## Goal

Portugal Real Estate Brokers want a machine learning model that predicts the price of a given house. The prediction API will be triggered automatically by an event-driven pipeline whenever a new listing is uploaded. If the model's predicted price is higher than the listed price, brokers will contact the owner immediately to try to buy the property below its estimated market value.

The objective is to build a regression model that predicts price from a listing's characteristics (location, property type, size, condition, amenities) and to deploy it as a containerized service callable via HTTP.

An accurate model would enable brokers to systematically identify underpriced properties across the full market, rather than relying on manual review of individual listings.

## Key Results

- Compared eight regression models and selected **XGBoost**, tuned via Bayesian optimization (Optuna), as the final model.
- Final test-set performance: MAE = 138 812 euro, RMSE = 359 592 euro, R² ≈ 0.545 - the model explains roughly 54% of price variance across the full range of listings, from modest apartments to multi-million-euro estates.
- Location and property type are the strongest price drivers (confirmed via both statistical hypothesis testing and SHAP analysis), outweighing raw size or room-count features.
- Linear models (Ridge, Lasso) performed poorly due to multicollinearity between correlated features (e.g. living area vs. built area, room counts) - a finding investigated and documented rather than 'fixed' by adjusting the data.
- Model ensembling (XGBoost + LightGBM) was tested but did not meaningfully outperform XGBoost alone, so the simpler single-model approach was deployed.

## Files included
- house_price_prediction.ipynb - main Jupyter notebook with complete analysis and modeling
- README.md - this file with project instructions
- data/portugal_listings.csv - dataset
- helpers.py - helper functions (preprocessing pipeline, Optuna tuning objectives, SHAP analysis)
- deployment/ - containerized model-serving service (FastAPI, Docker, GCP deployment)


## Dataset

The dataset contains over 170,000 property listings across 28 Portuguese districts. Each row is a property listing described by:

| Feature | Type | Description |
|---------|------|-------------|
| `price` | numeric (target) | Asking price of the property, in euros |
| `district`, `city`, `town` | categorical | Geographical location of the property |
| `property_type` | categorical | Type of property (e.g. Apartment, House, Land, Farm, Storage) |
| `energy_certificate` | categorical (ordinal) | Portuguese energy efficiency rating (A+ to G, or uncertified) |
| `conservation_status` | categorical (ordinal) | Condition of the property (New to Needs renovation) |
| `total_area`, `living_area`, `lot_size`, `built_area` | numeric | Various area measurements, in m² |
| `total_rooms`, `num_bedrooms`, `num_bathrooms`, `num_wc` | numeric | Room counts |
| `floor` | categorical | Floor the property is located on |
| `construction_year` | numeric | Year the property was built |
| `parking`, `garage`, `elevator`, `electric_car_charging` | numeric/boolean | Amenities |
| `publish_date` | datetime | Date the listing was published |

Source: [Real Estate Listings Portugal](https://www.kaggle.com/datasets) (Kaggle)

## Getting Started

### Step 1: (optional but recommended) Create a virtual environment:
    python -m venv venv

Once created, activate it:

    source venv/bin/activate  # for macOS / Linux
    venv\Scripts\activate     # for Windows

You should now see something like this in your terminal: (venv) your-username@your-computer:~/project-directory$

Any Python packages installed now will only be available inside this environment, keeping the project dependencies isolated.

### Step 2: Install Required Packages:

    pip install -r requirements.txt

This installs all packages needed to run the notebook, including: Jupyter, ipykernel, numpy, pandas, matplotlib, seaborn, scipy, scikit-learn, xgboost, lightgbm, shap, optuna and joblib.

For Jupyter notebook:

### Step 3: Register the venv as a Jupyter kernel:
    python -m ipykernel install --user --name house_price_venv --display-name "Python (house_price_venv)"

This makes your venv visible to Jupyter & VS Code so the notebook uses the correct environment.

### Step 4: Download the dataset
Download the dataset from the source above and place it at data/portugal_listings.csv, relative to the project root.

### Step 5: Open the Notebook
Navigate to notebook/house_price_prediction.ipynb in Jupyter or VS Code.

### Step 6: Select the kernel
Select the house_price_venv kernel in Jupyter or VS Code.

### Step 7: Run the Analysis
You can run all cells at once by clicking 'Run All' in the notebook menu bar at the top.

## Notebook Structure

The notebook is organized into the following sections:

1. **Goal** - outlines the objectives of the project and business context
2. **About the dataset** - information on the dataset structure and source
3. **Import Required Libraries** - import necessary packages for data analysis and modeling
4. **Data Loading and Inspecting** - load and inspect the raw CSV file
5. **Data Cleaning** - handle missing values, duplicates, impossible/implausible values and price outliers
6. **Dataset Holdout Split** - stratified split into training, validation and test sets
7. **Exploratory Data Analysis** - distributions, correlations and relationships between features and price
8. **Dataset Scoping** - apply findings from EDA (drop out-of-scope listings, redundant columns, ordinal encoding)
9. **Statistical Inference** - hypothesis tests and confidence intervals
10. **Data Preprocessing** - build the modeling pipeline (imputation, scaling, encoding)
11. **Modelling** - baseline model comparison, hyperparameter tuning, ensembling, SHAP feature importance and final test-set evaluation
12. **Model Serialization** - save the final model for deployment
13. **Conclusions**
14. **Limitations & Improvements**

## Deployment

The final trained model is containerized as a FastAPI service and deployed to Google Cloud Platform (Cloud Run).

**Live service URL:** https://house-price-api-211635149645.europe-west1.run.app

**Interactive API documentation (Swagger UI):** https://house-price-api-211635149645.europe-west1.run.app/docs

### Example request

```bash
curl -X POST "https://house-price-api-211635149645.europe-west1.run.app/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "num_bathrooms": 2,
       "parking": 1,
       "construction_year": 2005,
       "total_rooms": 4,
       "num_bedrooms": 3,
       "num_wc": 1,
       "living_area": 120,
       "lot_size": null,
       "built_area": 140,
       "floor_numeric": 2,
       "energy_certificate": "B",
       "conservation_status": "Good condition",
       "property_type": "Apartment",
       "district": "Lisboa",
       "garage": true,
       "elevator": true,
       "electric_car_charging": false
     }'
```

**Response:**
```json
{"predicted_price": 476495.72, "currency": "EUR"}
```