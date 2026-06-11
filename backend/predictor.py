"""
backend/predictor.py
---------------------
Core business-logic layer.
Orchestrates: model loading → prediction → DB storage → insight generation.
Kept framework-agnostic so it works with both Streamlit and FastAPI.
"""

from __future__ import annotations
import os
import sys
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List

# Allow relative imports when running as a package
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.train_model import predict as ml_predict, load_model, train_and_save
from database.db_manager import get_db_manager, BaseDB

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# DOMAIN CONSTANTS
# ─────────────────────────────────────────────
OPTIMAL_TEMP_RANGE  = (35.0, 42.0)   # °C
OPTIMAL_PH_RANGE    = (6.8, 7.4)
LOW_GAS_THRESHOLD   = 5.0            # m³ — alert if below this per 100 kg waste
HIGH_GAS_THRESHOLD  = 40.0           # m³ — excellent production marker


# ─────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────
@dataclass
class PredictionInput:
    temperature: float
    ph: float
    waste_quantity: float


@dataclass
class PredictionResult:
    predicted_gas: float
    efficiency_pct: float          # % of theoretical max
    status: str                    # "excellent" | "good" | "fair" | "poor"
    alerts: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.utcnow)


# ─────────────────────────────────────────────
# PREDICTOR SERVICE
# ─────────────────────────────────────────────
class BiogasPredictor:
    """
    Main prediction service.
    Usage:
        predictor = BiogasPredictor()
        result = predictor.run(temperature=38, ph=7.0, waste=200)
    """

    # Theoretical max yield used for efficiency calculation (m³/kg)
    _MAX_YIELD_PER_KG = 0.45

    def __init__(self, db: Optional[BaseDB] = None, model_dir: Optional[str] = None):
        self.model_dir = model_dir or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "models"
        )
        self.model_dir = os.path.normpath(self.model_dir)
        self.db = db or get_db_manager()
        self._ensure_model()

    # ── public ───────────────────────────────
    def run(
        self, temperature: float, ph: float, waste_quantity: float
    ) -> PredictionResult:
        """Full pipeline: validate → predict → analyse → persist → return."""
        inp = PredictionInput(temperature, ph, waste_quantity)
        self._validate(inp)

        predicted_gas = ml_predict(
            inp.temperature, inp.ph, inp.waste_quantity, self.model_dir
        )

        result = self._analyse(inp, predicted_gas)
        self._persist(inp, result)
        return result

    def get_history(self, n: int = 50) -> List[dict]:
        return self.db.get_recent_predictions(n)

    def db_healthy(self) -> bool:
        return self.db.health_check()

    # ── private helpers ───────────────────────
    def _ensure_model(self):
        model_path = os.path.join(self.model_dir, "biogas_model.pkl")
        if not os.path.exists(model_path):
            logger.info("Model not found — training now …")
            train_and_save(self.model_dir)

    def _validate(self, inp: PredictionInput):
        errors = []
        if not (15 <= inp.temperature <= 70):
            errors.append(f"Temperature {inp.temperature}°C is outside valid range [15–70°C].")
        if not (4.0 <= inp.ph <= 10.0):
            errors.append(f"pH {inp.ph} is outside valid range [4.0–10.0].")
        if not (1 <= inp.waste_quantity <= 10_000):
            errors.append(f"Waste {inp.waste_quantity} kg is outside valid range [1–10000 kg].")
        if errors:
            raise ValueError(" | ".join(errors))

    def _analyse(self, inp: PredictionInput, predicted_gas: float) -> PredictionResult:
        # Efficiency vs theoretical maximum
        max_possible = self._MAX_YIELD_PER_KG * inp.waste_quantity
        efficiency   = min((predicted_gas / max_possible) * 100, 100.0) if max_possible else 0.0

        alerts: List[str] = []
        recommendations: List[str] = []

        # Temperature checks
        if inp.temperature < OPTIMAL_TEMP_RANGE[0]:
            alerts.append(f"⚠️ Temperature {inp.temperature}°C is below optimal range (35–42°C).")
            recommendations.append("Increase digester temperature to 35–42°C for mesophilic bacteria.")
        elif inp.temperature > OPTIMAL_TEMP_RANGE[1]:
            alerts.append(f"⚠️ Temperature {inp.temperature}°C exceeds optimal range (35–42°C).")
            recommendations.append("Reduce temperature — excess heat inhibits methanogen activity.")

        # pH checks
        if inp.ph < OPTIMAL_PH_RANGE[0]:
            alerts.append(f"⚠️ pH {inp.ph} is acidic — below optimal range (6.8–7.4).")
            recommendations.append("Add lime or sodium bicarbonate to neutralise excess acidity.")
        elif inp.ph > OPTIMAL_PH_RANGE[1]:
            alerts.append(f"⚠️ pH {inp.ph} is alkaline — above optimal range (6.8–7.4).")
            recommendations.append("Add dilute organic acids or increase feedstock C/N ratio.")

        # Overall gas output level
        gas_per_100kg = (predicted_gas / inp.waste_quantity) * 100
        if gas_per_100kg < LOW_GAS_THRESHOLD:
            alerts.append("🔴 Predicted gas yield is critically low.")
            recommendations.append("Review feedstock composition and digester retention time.")

        # Status classification by efficiency
        if efficiency >= 75:
            status = "excellent"
        elif efficiency >= 55:
            status = "good"
        elif efficiency >= 35:
            status = "fair"
        else:
            status = "poor"

        return PredictionResult(
            predicted_gas=round(predicted_gas, 3),
            efficiency_pct=round(efficiency, 1),
            status=status,
            alerts=alerts,
            recommendations=recommendations,
        )

    def _persist(self, inp: PredictionInput, result: PredictionResult):
        record = {
            "temperature":    inp.temperature,
            "ph":             inp.ph,
            "waste_quantity": inp.waste_quantity,
            "predicted_gas":  result.predicted_gas,
            "efficiency_pct": result.efficiency_pct,
            "status":         result.status,
            "timestamp":      result.timestamp,
            "source":         "user",
        }
        try:
            self.db.insert_prediction(record)
        except Exception as exc:
            logger.error(f"DB persist failed: {exc}")
