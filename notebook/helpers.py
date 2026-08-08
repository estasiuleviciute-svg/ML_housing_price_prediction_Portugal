# Helper functions for the Travel Insurance Prediction project

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score, recall_score, precision_score
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
import lightgbm as lgb
import shap


def count_outliers_iqr(df, col):
    """Count outliers in a column using the IQR method.

    Args:
        df: pandas DataFrame
        col: column name (str)

    Returns:
        tuple of (number of outliers, lower bound, upper bound)
    """
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = df[(df[col] < lower) | (df[col] > upper)]
    return len(outliers), lower, upper

def rf_duplicate_leakage_check(data, target='travel_insurance', random_state=42):
    """Train a Random Forest and return key test metrics.

    Used to quantify duplicate-row leakage: Random Forest is the most
    sensitive model to duplicates (its deep trees memorize individual
    rows), so it dramatizes the leakage effect.

    Args:
        data: pandas DataFrame including the target column
        target: name of the target column (default 'TravelInsurance')
        random_state: seed for reproducibility

    Returns:
        dict of {metric_name: score} for ROC-AUC, F1, Recall, Precision
    """
    X = data.drop(columns=[target])
    y = data[target]
    number = X.select_dtypes(include=np.number).columns.tolist()
    category = X.select_dtypes(include='object').columns.tolist()

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y)

    prep = ColumnTransformer([
        ('number', StandardScaler(), number),
        ('category', OneHotEncoder(drop='first', handle_unknown='ignore'), category)
    ])
    pipe = Pipeline([('prep', prep),
                     ('model', RandomForestClassifier(random_state=random_state))])
    pipe.fit(Xtr, ytr)

    y_pred = pipe.predict(Xte)
    y_prob = pipe.predict_proba(Xte)[:, 1]
    return {
        'ROC-AUC':   roc_auc_score(yte, y_prob),
        'F1':        f1_score(yte, y_pred),
        'Recall':    recall_score(yte, y_pred),
        'Precision': precision_score(yte, y_pred),
    }


def build_preprocessor(numeric_features, boolean_features, categorical_features):
    """
    Builds a ColumnTransformer for house price modeling:
    - numeric_features: median-imputed, then standard-scaled
    - boolean_features: most-frequent-imputed
    - categorical_features: most-frequent-imputed, then one-hot encoded
    """
    preprocessor = ColumnTransformer(transformers=[
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), numeric_features),
        ('bool', SimpleImputer(strategy='most_frequent'), boolean_features),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore'))
        ]), categorical_features),
    ])
    return preprocessor


def tunned_lgbm(trial, preprocessor, X_train, y_train, X_val, y_val):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 800),
        "num_leaves": trial.suggest_int("num_leaves", 15, 255),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        "random_state": 42,
        "verbosity": -1,
    }
    pipe = Pipeline([('preprocessor', preprocessor), ('regressor', lgb.LGBMRegressor(**params))])
    pipe.fit(X_train, y_train)
    preds = np.exp(pipe.predict(X_val))
    return np.sqrt(mean_squared_error(y_val, preds))


def tunned_xgb(trial, preprocessor, X_train, y_train, X_val, y_val):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 800),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-3, 5.0, log=True),
        "random_state": 42,
    }
    pipe = Pipeline([('preprocessor', preprocessor), ('regressor', xgb.XGBRegressor(**params))])
    pipe.fit(X_train, y_train)
    preds = np.exp(pipe.predict(X_val))
    return np.sqrt(mean_squared_error(y_val, preds))


def tunned_rf(trial, preprocessor, X_train, y_train, X_val, y_val):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "max_depth": trial.suggest_int("max_depth", 5, 25),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        "random_state": 42,
        "n_jobs": -1,
    }
    pipe = Pipeline([('preprocessor', preprocessor), ('regressor', RandomForestRegressor(**params))])
    pipe.fit(X_train, y_train)
    preds = np.exp(pipe.predict(X_val))
    return np.sqrt(mean_squared_error(y_val, preds))

def run_shap_analysis(model_name, fitted_pipelines, X_data, sample_size=2000, random_state=42):
    """
    Runs SHAP TreeExplainer analysis on a fitted pipeline.
    model_name: key into fitted_pipelines, e.g. 'LightGBM', 'XGBoost', 'RandomForest'
    """
    pipe = fitted_pipelines[model_name]

    # Sample for speed (SHAP doesn't need the full dataset for a representative plot)
    X_sample = X_data.sample(min(sample_size, len(X_data)), random_state=random_state)

    X_sample_transformed = pipe.named_steps['preprocessor'].transform(X_sample)
    feature_names = pipe.named_steps['preprocessor'].get_feature_names_out()

    X_sample_transformed_df = pd.DataFrame(
        X_sample_transformed.toarray() if hasattr(X_sample_transformed, 'toarray') else X_sample_transformed,
        columns=feature_names
    )

    explainer = shap.TreeExplainer(pipe.named_steps['regressor'])
    shap_values = explainer(X_sample_transformed_df)

    print(f"--- SHAP Analysis: {model_name} ---")
    shap.plots.beeswarm(shap_values, max_display=20)

    return shap_values, X_sample_transformed_df