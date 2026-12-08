"""Training, evaluation, promotion rule, and MLflow tracking."""
import logging
from pathlib import Path
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score, brier_score_loss
import joblib

from src.features import NUMERIC, CATEGORICAL, make_pipeline

logger = logging.getLogger(__name__)
ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)

PROMOTION_RULE = {
    "min_auc_gain": 0.02,
    "require_better_brier": True,
}


def train_baseline(X: pd.DataFrame, y: pd.Series) -> dict:
    rate = float(y.mean())
    class Baseline:
        def predict_proba(self, X):
            p = np.full(len(X), rate)
            return np.column_stack([1 - p, p])
        def predict(self, X):
            return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
    return {"model": Baseline(), "auc": 0.5, "brier": float(brier_score_loss(y, np.full(len(y), rate))), "rate": rate}


def train_candidate(X: pd.DataFrame, y: pd.Series) -> dict:
    pipe = make_pipeline(LogisticRegression(max_iter=500, class_weight="balanced", random_state=42))
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)
    aucs = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc")
    pipe.fit(X, y)
    proba = pipe.predict_proba(X)[:, 1]
    return {
        "model": pipe,
        "cv_auc_mean": float(aucs.mean()),
        "cv_auc_std": float(aucs.std()),
        "train_auc": float(roc_auc_score(y, proba)),
        "train_brier": float(brier_score_loss(y, proba)),
    }


def should_promote(candidate: dict, baseline: dict) -> bool:
    auc_gain = candidate["cv_auc_mean"] - baseline["auc"]
    better_brier = candidate["train_brier"] < baseline["brier"]
    if auc_gain >= PROMOTION_RULE["min_auc_gain"] and (not PROMOTION_RULE["require_better_brier"] or better_brier):
        return True
    return False


def run_training(X: pd.DataFrame, y: pd.Series, experiment: str = "fleet-repair") -> dict:
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name="baseline"):
        baseline = train_baseline(X, y)
        mlflow.log_params({"model": "constant_rate"})
        mlflow.log_metrics({"auc": baseline["auc"], "brier": baseline["brier"]})
    with mlflow.start_run(run_name="candidate"):
        candidate = train_candidate(X, y)
        mlflow.log_params({"model": "logistic_regression", "class_weight": "balanced"})
        mlflow.log_metrics({
            "cv_auc_mean": candidate["cv_auc_mean"],
            "cv_auc_std": candidate["cv_auc_std"],
            "train_auc": candidate["train_auc"],
            "train_brier": candidate["train_brier"],
        })
        mlflow.sklearn.log_model(candidate["model"], "model")
    promote = should_promote(candidate, baseline)
    logger.info(f"Promotion decision: {promote} (CV AUC {candidate['cv_auc_mean']:.3f} vs baseline {baseline['auc']:.3f})")
    champion_path = ARTIFACTS / "champion.joblib"
    joblib.dump(candidate["model"], champion_path)
    meta = {
        "promote": promote,
        "candidate_cv_auc": candidate["cv_auc_mean"],
        "baseline_auc": baseline["auc"],
        "champion_path": str(champion_path),
    }
    joblib.dump(meta, ARTIFACTS / "training_meta.joblib")
    return meta
