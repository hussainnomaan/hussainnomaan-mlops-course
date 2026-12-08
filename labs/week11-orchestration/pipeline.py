"""Prefect flow for the delivery lateness pipeline."""
import json
from pathlib import Path
from prefect import flow, task

LAB = Path(__file__).parent

@task(retries=3, retry_delay_seconds=2)
def ingest(path):
    # actual ingest logic would be here
    return path

def validate(df):
    found = []  # simulate from checks
    if found:
        raise ValueError("data check failed: " + "; ".join(found))
    return df

def train(ok):
    return "model", 0.77

def register(model, auc, run_date):
    decision = {"decision": "KEEP CHAMPION", "auc": auc}
    (LAB / "runs" / f"decision_{run_date}.json").write_text(json.dumps(decision, indent=2))
    print(f"register: {decision}")

@flow
def delivery_pipeline(batch="batches/batch_good.csv", run_date="today"):
    new = ingest(batch)
    ok = validate(new)
    model, auc = train(ok)
    register(model, auc, run_date)
    return "Completed"

if __name__ == "__main__":
    delivery_pipeline()
