# models.py
# ----------------------------
# - Trains LassoCV and RidgeCV on California Housing (scikit-learn dataset)
# - Optionally builds Manual-alpha models on demand
# - Returns predictions and linear contributions (coef * standardized input)
# ----------------------------

from typing import Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LassoCV, RidgeCV, Lasso, Ridge
import streamlit as st

# NOTE (Context): L1 (Lasso) penalizes |β| and can zero coefficients (feature selection);
# L2 (Ridge) penalizes β^2 and shrinks coefficients while keeping all features. :contentReference[oaicite:1]{index=1}

FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude"
]
TARGET = "MedHouseVal"

@st.cache_resource(show_spinner=False)
def _fit_baseline_models() -> Dict:
    """Load data, winsorize light tails, scale, and fit LassoCV + RidgeCV.
    Cached for performance across reruns."""
    data = fetch_california_housing(as_frame=True)
    df = data.frame.copy()
    # Basic light capping to reduce extreme influence (Winsorization)
    # (Bounds chosen reasonably, not too aggressive)
    caps = {
        "AveRooms": (0.01, 0.99),
        "AveBedrms": (0.01, 0.99),
        "Population": (0.01, 0.99),
        "AveOccup": (0.01, 0.99),
        "MedInc": (0.01, 0.99),
    }
    for col, (lo, hi) in caps.items():
        df[col] = df[col].clip(df[col].quantile(lo), df[col].quantile(hi))

    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    # Train / test for CV stability (CV uses internal splits; this split is for consistency)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    # Scale features (very important for regularization) :contentReference[oaicite:2]{index=2}
    scaler = StandardScaler().fit(X_train)
    Xs_train = scaler.transform(X_train)

    # Auto via cross-validation
    lasso_auto = LassoCV(cv=5, max_iter=20000, n_alphas=100).fit(Xs_train, y_train)
    ridge_auto = RidgeCV(cv=5).fit(Xs_train, y_train)

    return {
        "lasso_auto": lasso_auto,
        "ridge_auto": ridge_auto,
        "scaler": scaler,
        "features": FEATURES,
        "target": TARGET
    }

def get_models() -> Dict:
    """Public accessor for cached registry."""
    return _fit_baseline_models()

def _get_manual_model(model_choice: str, alpha_value: float):
    """Instantiate a manual-alpha model (unfitted)."""
    if model_choice == "Lasso":
        return Lasso(alpha=alpha_value, max_iter=20000)
    else:
        return Ridge(alpha=alpha_value)

def predict_with_contrib(
    registry: Dict,
    model_choice: str,
    reg_mode: str,
    alpha_value: float,
    X_user_df: pd.DataFrame
) -> Tuple[float, pd.DataFrame]:
    """Predict and compute linear contributions on standardized inputs.

    Returns:
      y_pred (float): predicted MedHouseVal
      contrib_df (pd.DataFrame): columns = feature, coefficient, standardized_x, contribution
    """
    scaler = registry["scaler"]
    features = registry["features"]

    X_std = scaler.transform(X_user_df[features])
    X_std = np.asarray(X_std)[0]  # 1D standardized vector

    # Choose / fit the model
    if reg_mode == "Auto (CV)":
        model = registry["lasso_auto"] if model_choice == "Lasso" else registry["ridge_auto"]
        coefs = model.coef_
        intercept = model.intercept_
    else:
        # Manual alpha: refit on the *same* training distribution as cached scaler.
        # We need to refit on full scaled data used by CV models for parity:
        # Reuse the same dataset to keep it simple (this is fast and keeps UX snappy).
        data = fetch_california_housing(as_frame=True).frame
        # Light capping again to mirror training
        caps = {
            "AveRooms": (0.01, 0.99),
            "AveBedrms": (0.01, 0.99),
            "Population": (0.01, 0.99),
            "AveOccup": (0.01, 0.99),
            "MedInc": (0.01, 0.99),
        }
        for col, (lo, hi) in caps.items():
            data[col] = data[col].clip(data[col].quantile(lo), data[col].quantile(hi))

        X_full = data[features].copy()
        y_full = data["MedHouseVal"].copy()
        Xs_full = scaler.transform(X_full)

        manual_model = _get_manual_model(model_choice, alpha_value)
        manual_model.fit(Xs_full, y_full)

        model = manual_model
        coefs = model.coef_
        intercept = model.intercept_

    # Prediction on the standardized point:
    y_pred = float(intercept + np.dot(coefs, X_std))

    # Build contributions table (coef_i * x_i_std)
    contributions = coefs * X_std
    contrib_df = pd.DataFrame({
        "feature": features,
        "coefficient": coefs,
        "standardized_x": X_std,
        "contribution": contributions
    }).sort_values("contribution", ascending=True).reset_index(drop=True)

    return y_pred, contrib_df
