"""Ingestion: load history and monthly batches with retries and error logging."""
import logging
from pathlib import Path
import pandas as pd
from tenacity import retry, stop_after_attempt, wait_fixed

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BASE = Path(__file__).resolve().parents[1]
HISTORY = BASE / "data" / "history"
BATCHES = BASE / "data" / "batches"


@retry(stop=stop_after_attempt(3), wait=wait_fixed(2))
def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return pd.read_csv(path)


def load_vehicles() -> pd.DataFrame:
    logger.info("Loading vehicles table")
    return _read_csv(HISTORY / "vehicles.csv")


def load_history() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return vehicles, all history telemetry, all history repairs."""
    vehicles = load_vehicles()
    telemetry = pd.concat(
        [_read_csv(p) for p in sorted(HISTORY.glob("telemetry_*.csv"))],
        ignore_index=True,
    )
    repairs = pd.concat(
        [_read_csv(p) for p in sorted(HISTORY.glob("repairs_*.csv"))],
        ignore_index=True,
    )
    logger.info(f"History loaded: {len(telemetry)} telemetry rows, {len(repairs)} repairs")
    return vehicles, telemetry, repairs


def load_batch(year_month: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load one monthly batch (telemetry + repairs). year_month like '2025-07'."""
    t_path = BATCHES / f"telemetry_{year_month}.csv"
    r_path = BATCHES / f"repairs_{year_month}.csv"
    telemetry = _read_csv(t_path)
    repairs = _read_csv(r_path)
    logger.info(f"Batch {year_month}: {len(telemetry)} telemetry, {len(repairs)} repairs")
    return telemetry, repairs


def load_all_batches() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load every available monthly batch."""
    t_files = sorted(BATCHES.glob("telemetry_*.csv"))
    r_files = sorted(BATCHES.glob("repairs_*.csv"))
    telemetry = pd.concat([_read_csv(p) for p in t_files], ignore_index=True) if t_files else pd.DataFrame()
    repairs = pd.concat([_read_csv(p) for p in r_files], ignore_index=True) if r_files else pd.DataFrame()
    logger.info(f"All batches: {len(telemetry)} telemetry, {len(repairs)} repairs")
    return telemetry, repairs
