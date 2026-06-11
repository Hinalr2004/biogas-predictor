"""
models/train_model.py
---------------------
Trains a biogas production prediction model using scikit-learn.
Saves the trained model to disk for use in the application.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import os
import json
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# 1. SAMPLE DATASET (simulated domain data)
# ─────────────────────────────────────────────
def generate_dataset() -> pd.DataFrame:
    """
    Generate a realistic simulated dataset for biogas prediction.
    Features: Temperature (°C), pH, Waste_Quantity (kg)
    Target:   Gas_Production (m³)
    """
    np.random.seed(42)
    n = 200  # enough samples for meaningful ML

    temperature = np.random.uniform(25, 55, n)          # optimal: 35–42°C
    ph          = np.random.uniform(6.0, 8.5, n)        # optimal: 6.8–7.4
    waste       = np.random.uniform(10, 500, n)         # kg per batch

    # Physics-inspired formula with noise
    # Gas ~ k * waste * temp_factor * ph_factor
    temp_factor = np.exp(-0.003 * (temperature - 38) ** 2)   # bell curve at 38°C
    ph_factor   = np.exp(-0.5  * (ph - 7.0) ** 2)            # bell curve at pH 7
    base        = 0.45 * waste * temp_factor * ph_factor
    noise       = np.random.normal(0, 0.03 * base)
    gas_production = np.clip(base + noise, 0.5, None).round(4)

    df = pd.DataFrame({
        "Temperature": temperature.round(2),
        "pH":          ph.round(2),
        "Waste_Quantity": waste.round(2),
        "Gas_Production": gas_production
    })
    return df


# ─────────────────────────────────────────────
# 2. MODEL TRAINING
# ─────────────────────────────────────────────
def train_and_save(model_dir: str = None) -> dict:
    """
    Train the best model, evaluate it, and persist to disk.
    Returns a dict with performance metrics.
    """
    if model_dir is None:
        model_dir = os.path.dirname(os.path.abspath(__file__))

    logger.info("Generating training dataset …")
    df = generate_dataset()

    X = df[["Temperature", "pH", "Waste_Quantity"]]
    y = df["Gas_Production"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scale features
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    # Train Gradient Boosting (best performer on this type of data)
    model = GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.08,
        max_depth=4,
        random_state=42
    )
    model.fit(X_train_sc, y_train)

    # Evaluate
    y_pred = model.predict(X_test_sc)
    metrics = {
        "r2":   round(r2_score(y_test, y_pred), 4),
        "mae":  round(mean_absolute_error(y_test, y_pred), 4),
        "rmse": round(np.sqrt(mean_squared_error(y_test, y_pred)), 4),
        "cv_r2": round(
            cross_val_score(model, scaler.transform(X), y, cv=5, scoring="r2").mean(), 4
        ),
    }
    logger.info(f"Model metrics: {metrics}")

    # Persist
    model_path  = os.path.join(model_dir, "biogas_model.pkl")
    scaler_path = os.path.join(model_dir, "scaler.pkl")
    meta_path   = os.path.join(model_dir, "model_meta.json")

    joblib.dump(model,  model_path)
    joblib.dump(scaler, scaler_path)

    meta = {
        "model_type": "GradientBoostingRegressor",
        "features":   ["Temperature", "pH", "Waste_Quantity"],
        "target":     "Gas_Production",
        "metrics":    metrics,
        "trained_on": str(pd.Timestamp.now()),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    # Also save sample data for seeding the DB
    sample_path = os.path.join(model_dir, "sample_data.csv")
    df.head(30).to_csv(sample_path, index=False)

    logger.info(f"Model saved → {model_path}")
    logger.info(f"Scaler saved → {scaler_path}")
    return metrics


# ─────────────────────────────────────────────
# 3. PREDICT HELPER
# ─────────────────────────────────────────────
def load_model(model_dir: str = None):
    """Load persisted model and scaler. Returns (model, scaler)."""
    if model_dir is None:
        model_dir = os.path.dirname(os.path.abspath(__file__))
    model  = joblib.load(os.path.join(model_dir, "biogas_model.pkl"))
    scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
    return model, scaler


def predict(temperature: float, ph: float, waste: float, model_dir: str = None) -> float:
    """
    Predict gas production (m³) for given inputs.
    Raises ValueError on invalid input ranges.
    """
    # Input validation
    if not (15 <= temperature <= 70):
        raise ValueError(f"Temperature {temperature}°C out of range [15, 70]")
    if not (4.0 <= ph <= 10.0):
        raise ValueError(f"pH {ph} out of range [4.0, 10.0]")
    if not (1 <= waste <= 10000):
        raise ValueError(f"Waste {waste} kg out of range [1, 10000]")

    model, scaler = load_model(model_dir)
    features = pd.DataFrame(
        [[temperature, ph, waste]],
        columns=["Temperature", "pH", "Waste_Quantity"]
    )
    features_sc = scaler.transform(features)
    prediction = float(model.predict(features_sc)[0])
    return round(max(prediction, 0.0), 4)


if __name__ == "__main__":
    metrics = train_and_save()
    print("\n✅ Training complete.")
    print(f"   R²   : {metrics['r2']}")
    print(f"   MAE  : {metrics['mae']} m³")
    print(f"   RMSE : {metrics['rmse']} m³")
    print(f"   CV R²: {metrics['cv_r2']}")
