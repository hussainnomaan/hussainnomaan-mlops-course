"""Tests for data, unit logic, and model."""
import pytest
import pandas as pd
import numpy as np
from src.validate import validate_telemetry, validate_vehicles
from src.features import clean_telemetry, build_target
from src.train import should_promote, PROMOTION_RULE
from src.drift import population_stability_index, ALERT_RULE


def test_validate_telemetry_fails_on_missing_col():
    df = pd.DataFrame({"date": ["2025-01-01"], "vehicle_id": ["V001"]})
    with pytest.raises(ValueError):
        validate_telemetry(df)


def test_clean_drops_driver_name():
    df = pd.DataFrame({
        "date": ["2025-01-01"],
        "vehicle_id": ["v001"],
        "driver_name": ["Alice"],
        "odometer_km": [1000],
        "km_today": [50],
    })
    out = clean_telemetry(df)
    assert "driver_name" not in out.columns
    assert out["vehicle_id"].iloc[0] == "V001"


def test_promotion_rule():
    candidate = {"cv_auc_mean": 0.75, "train_brier": 0.18}
    baseline = {"auc": 0.50, "brier": 0.22}
    assert should_promote(candidate, baseline) is True
    weak = {"cv_auc_mean": 0.51, "train_brier": 0.21}
    assert should_promote(weak, baseline) is False


def test_psi_identical():
    a = np.random.normal(0, 1, 1000)
    assert population_stability_index(a, a) < 0.01


def test_alert_rule_thresholds():
    assert ALERT_RULE["psi_warn"] == 0.10
    assert ALERT_RULE["psi_act"] == 0.25
