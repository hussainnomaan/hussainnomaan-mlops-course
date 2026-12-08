"""Validation checks that fail loudly on bad batches."""
import logging
import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_TELEMETRY = [
    "date", "vehicle_id", "odometer_km", "km_today", "engine_hours_today",
    "idle_min", "avg_speed_kmh", "harsh_brake_count", "harsh_accel_count",
    "max_engine_temp_c", "min_oil_pressure_kpa", "min_battery_v",
    "min_tire_pressure_kpa", "fuel_l_per_100km", "cargo_load_pct",
]
REQUIRED_REPAIRS = ["repair_id", "vehicle_id", "repair_date", "repair_type", "planned"]
REQUIRED_VEHICLES = ["vehicle_id", "vehicle_type", "make", "model_year", "depot", "fuel_type"]


def validate_telemetry(df: pd.DataFrame, name: str = "telemetry") -> None:
    missing = [c for c in REQUIRED_TELEMETRY if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing}")
    if df["vehicle_id"].isna().any():
        raise ValueError(f"{name}: null vehicle_id")
    if (df["odometer_km"] < 0).any():
        raise ValueError(f"{name}: negative odometer")
    if df.duplicated(subset=["vehicle_id", "date"]).any():
        logger.warning(f"{name}: duplicate vehicle-date rows detected")
    logger.info(f"{name} validation passed ({len(df)} rows)")


def validate_repairs(df: pd.DataFrame, name: str = "repairs") -> None:
    missing = [c for c in REQUIRED_REPAIRS if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing}")
    logger.info(f"{name} validation passed ({len(df)} rows)")


def validate_vehicles(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_VEHICLES if c not in df.columns]
    if missing:
        raise ValueError(f"vehicles: missing columns {missing}")
    if df["vehicle_id"].duplicated().any():
        raise ValueError("vehicles: duplicate vehicle_id")
    logger.info(f"vehicles validation passed ({len(df)} rows)")
