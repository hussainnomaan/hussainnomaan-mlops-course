"""Drift detection and alert rule."""
import logging
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

logger = logging.getLogger(__name__)

ALERT_RULE = {
    "psi_warn": 0.10,
    "psi_act": 0.25,
    "consecutive_windows": 2,
}


def population_stability_index(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    if len(ref) < 10 or len(cur) < 10:
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def check_drift(reference: pd.DataFrame, current: pd.DataFrame, features: list[str]) -> dict:
    results = {}
    alerts = []
    for feat in features:
        if feat not in reference.columns or feat not in current.columns:
            continue
        psi = population_stability_index(reference[feat].values, current[feat].values)
        ks_stat, ks_p = ks_2samp(reference[feat].dropna(), current[feat].dropna())
        results[feat] = {"psi": round(psi, 4), "ks": round(ks_stat, 4), "ks_p": round(ks_p, 4)}
        if psi >= ALERT_RULE["psi_act"]:
            alerts.append(f"{feat} PSI={psi:.3f} (act)")
        elif psi >= ALERT_RULE["psi_warn"]:
            alerts.append(f"{feat} PSI={psi:.3f} (warn)")
    status = "act" if any("act" in a for a in alerts) else ("warn" if alerts else "ok")
    logger.info(f"Drift status: {status} | alerts: {alerts}")
    return {"status": status, "alerts": alerts, "details": results}
