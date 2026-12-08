"""FastAPI serving endpoint with input validation and API key."""
import os
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel, Field

app = FastAPI(title="Fleet Repair Prediction API")

MODEL_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "champion.joblib"
API_KEY = os.environ.get("FLEET_API_KEY", "dev-key-change-me")

model = None


def get_model():
    global model
    if model is None:
        if not MODEL_PATH.exists():
            raise RuntimeError("Champion model not found. Run the pipeline first.")
        model = joblib.load(MODEL_PATH)
    return model


class PredictRequest(BaseModel):
    km_today: float = Field(..., ge=0)
    engine_hours_today: float = Field(..., ge=0)
    idle_min: float = Field(..., ge=0)
    avg_speed_kmh: float = Field(..., ge=0)
    harsh_brake_count: int = Field(..., ge=0)
    harsh_accel_count: int = Field(..., ge=0)
    max_engine_temp_c: float
    min_oil_pressure_kpa: float
    min_battery_v: float
    min_tire_pressure_kpa: float
    fuel_l_per_100km: float
    cargo_load_pct: float = Field(..., ge=0, le=100)
    days_since_service: float = Field(..., ge=0)
    km_since_service: float = Field(..., ge=0)
    vehicle_age: int = Field(..., ge=0)
    vehicle_type: str
    fuel_type: str
    depot: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest, x_api_key: str = Header(None)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")
    m = get_model()
    df = pd.DataFrame([req.model_dump()])
    proba = float(m.predict_proba(df)[0, 1])
    return {"probability_unplanned_repair_14d": round(proba, 4), "alert": proba > 0.3}
