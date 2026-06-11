"""
backend/api.py
--------------
Optional FastAPI REST layer.
Run: uvicorn backend.api:app --reload
"""

from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from typing import List
import logging

from backend.predictor import BiogasPredictor

logger = logging.getLogger(__name__)
app = FastAPI(
    title="Biogas Prediction API",
    description="AI-powered biogas production prediction system",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = BiogasPredictor()


# ── Schemas ──────────────────────────────────
class PredictRequest(BaseModel):
    temperature: float = Field(..., ge=15, le=70, description="Digester temperature (°C)")
    ph: float          = Field(..., ge=4.0, le=10.0, description="pH level")
    waste_quantity: float = Field(..., ge=1, le=10000, description="Waste input (kg)")


class PredictResponse(BaseModel):
    predicted_gas:    float
    efficiency_pct:   float
    status:           str
    alerts:           List[str]
    recommendations:  List[str]


# ── Routes ───────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "db_connected": predictor.db_healthy()}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    try:
        result = predictor.run(req.temperature, req.ph, req.waste_quantity)
        return PredictResponse(
            predicted_gas   = result.predicted_gas,
            efficiency_pct  = result.efficiency_pct,
            status          = result.status,
            alerts          = result.alerts,
            recommendations = result.recommendations,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.error(f"Prediction error: {exc}")
        raise HTTPException(status_code=500, detail="Internal prediction error.")


@app.get("/history")
def history(n: int = 50):
    records = predictor.get_history(n)
    # Serialize datetime
    for r in records:
        if "timestamp" in r:
            r["timestamp"] = str(r["timestamp"])
    return {"count": len(records), "data": records}
