"""Feature engineering and preprocessing. One pipeline for train and serve."""
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline


NUMERIC = [
    "km_today", "engine_hours_today", "idle_min", "avg_speed_kmh",
    "harsh_brake_count", "harsh_accel_count", "max_engine_temp_c",
    "min_oil_pressure_kpa", "min_battery_v", "min_tire_pressure_kpa",
    "fuel_l_per_100km", "cargo_load_pct", "days_since_service",
    "km_since_service", "vehicle_age",
]
CATEGORICAL = ["vehicle_type", "fuel_type", "depot"]


def clean_telemetry(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning. Does not touch original files."""
    out = df.copy()
    out["vehicle_id"] = out["vehicle_id"].astype(str).str.strip().str.upper()
    if "driver_name" in out.columns:
        out = out.drop(columns=["driver_name"])
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    if "last_service_date" in out.columns:
        out["last_service_date"] = pd.to_datetime(out["last_service_date"], errors="coerce")
    for col in ["km_today", "engine_hours_today", "idle_min", "avg_speed_kmh",
                "harsh_brake_count", "harsh_accel_count", "cargo_load_pct"]:
        if col in out.columns:
            out[col] = out[col].clip(lower=0)
    if "max_engine_temp_c" in out.columns:
        out["max_engine_temp_c"] = out["max_engine_temp_c"].clip(lower=40, upper=150)
    if "min_battery_v" in out.columns:
        out["min_battery_v"] = out["min_battery_v"].clip(lower=8, upper=15)
    out = out.drop_duplicates(subset=["vehicle_id", "date"], keep="last")
    return out


def add_features(telemetry: pd.DataFrame, vehicles: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features. Uses only information known on the row date."""
    df = telemetry.merge(vehicles, on="vehicle_id", how="left")
    if "last_service_date" in df.columns:
        df["days_since_service"] = (df["date"] - df["last_service_date"]).dt.days.fillna(999)
    else:
        df["days_since_service"] = 999
    if "last_service_odometer_km" in df.columns and "odometer_km" in df.columns:
        df["km_since_service"] = (df["odometer_km"] - df["last_service_odometer_km"]).clip(lower=0)
    else:
        df["km_since_service"] = 0
    if "model_year" in df.columns:
        df["vehicle_age"] = df["date"].dt.year - df["model_year"]
    else:
        df["vehicle_age"] = 5
    for c in NUMERIC:
        if c in df.columns:
            df[c] = df[c].fillna(df[c].median() if df[c].notna().any() else 0)
    for c in CATEGORICAL:
        if c in df.columns:
            df[c] = df[c].fillna("unknown")
    return df


def build_target(telemetry: pd.DataFrame, repairs: pd.DataFrame) -> pd.Series:
    """Label = 1 if an unplanned repair occurs in the next 14 days."""
    repairs = repairs.copy()
    repairs["repair_date"] = pd.to_datetime(repairs["repair_date"], errors="coerce")
    unplanned = repairs[repairs["planned"].astype(str).str.upper() != "Y"]
    tel = telemetry[["vehicle_id", "date"]].copy()
    tel["date"] = pd.to_datetime(tel["date"])
    merged = tel.merge(unplanned[["vehicle_id", "repair_date"]], on="vehicle_id", how="left")
    merged["hit"] = (
        (merged["repair_date"] > merged["date"])
        & (merged["repair_date"] <= merged["date"] + pd.Timedelta(days=14))
    )
    y = merged.groupby(["vehicle_id", "date"])["hit"].any().astype(int)
    max_date = tel["date"].max()
    cutoff = max_date - pd.Timedelta(days=14)
    y = y.reset_index()
    y = y[y["date"] <= cutoff]
    return y.set_index(["vehicle_id", "date"])["hit"]


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ],
        remainder="drop",
    )


def make_pipeline(model) -> Pipeline:
    return Pipeline([("prep", make_preprocessor()), ("model", model)])
