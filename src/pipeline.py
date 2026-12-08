"""End-to-end orchestrated pipeline (simple script)."""
import logging
from pathlib import Path
import pandas as pd
import joblib

from src.ingest import load_history, load_all_batches
from src.validate import validate_telemetry, validate_repairs, validate_vehicles
from src.features import clean_telemetry, add_features, build_target, NUMERIC
from src.train import run_training
from src.drift import check_drift

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)
ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)


def main():
    logger.info("=== Fleet Repair Pipeline Start ===")
    vehicles, telemetry, repairs = load_history()
    validate_vehicles(vehicles)
    validate_telemetry(telemetry, "history_telemetry")
    validate_repairs(repairs, "history_repairs")
    telemetry = clean_telemetry(telemetry)
    repairs = repairs.copy()
    repairs["repair_date"] = pd.to_datetime(repairs["repair_date"], errors="coerce")
    featured = add_features(telemetry, vehicles)
    y = build_target(featured, repairs)
    train = featured.merge(y.reset_index(), on=["vehicle_id", "date"], how="inner")
    train = train.dropna(subset=NUMERIC + ["vehicle_type", "fuel_type", "depot"])
    X = train[NUMERIC + ["vehicle_type", "fuel_type", "depot"]]
    y_train = train["hit"]
    logger.info(f"Training set: {len(X)} rows, positive rate {y_train.mean():.3f}")
    meta = run_training(X, y_train)
    logger.info(f"Training meta: {meta}")
    batch_tel, batch_rep = load_all_batches()
    if not batch_tel.empty:
        validate_telemetry(batch_tel, "batch_telemetry")
        batch_tel = clean_telemetry(batch_tel)
        batch_feat = add_features(batch_tel, vehicles)
        drift = check_drift(featured, batch_feat, NUMERIC[:8])
        joblib.dump(drift, ARTIFACTS / "drift_report.joblib")
        logger.info(f"Drift decision: {drift['status']}")
        if drift["status"] == "act":
            logger.info("Action: retrain recommended (drift exceeds act threshold)")
        elif drift["status"] == "warn":
            logger.info("Action: monitor closely, do not retrain yet")
        else:
            logger.info("Action: no action, data stable")
    logger.info("=== Pipeline complete. Champion saved to artifacts/champion.joblib ===")


if __name__ == "__main__":
    main()
