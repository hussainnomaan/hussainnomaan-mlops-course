# Fleet Unplanned Repair Prediction — MLOps Final Project

**Partners:** Fnu Mohammed Nomaan Hussain and [partner name]  
**Scenario:** Predict which of ~200 delivery vehicles will need an unplanned repair in the next 14 days so maintenance can schedule them early.

## Run from a fresh clone

```bash
# 1. Clone and enter
git clone <your-repo-url>
cd <repo>

# 2. Create environment
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
pip install tenacity        # used by ingestion retries

# 3. Get the data
# The original files live in the course repo under project/data/
# Either copy them here, or leave this note and pull from upstream:
#   git fetch upstream && git merge upstream/main
# Then copy project/data/history and project/data/batches into data/

# 4. Run the full pipeline
python -m src.pipeline

# 5. Serve the champion model
export FLEET_API_KEY=dev-key-change-me
uvicorn src.serve:app --host 0.0.0.0 --port 8000

# 6. Example call
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -H "x-api-key: dev-key-change-me" \
  -d '{"km_today":80,"engine_hours_today":2.1,"idle_min":15,"avg_speed_kmh":45,
       "harsh_brake_count":1,"harsh_accel_count":0,"max_engine_temp_c":92,
       "min_oil_pressure_kpa":250,"min_battery_v":12.4,"min_tire_pressure_kpa":220,
       "fuel_l_per_100km":14.5,"cargo_load_pct":60,"days_since_service":45,
       "km_since_service":3200,"vehicle_age":6,"vehicle_type":"van",
       "fuel_type":"diesel","depot":"East"}'
```

## Results and decisions

- **Baseline:** constant positive-rate model, AUC 0.50.  
- **Champion:** logistic regression with class_weight=balanced. Repeated 5×2 stratified CV. Promotion rule (committed before Oct/Nov batches): promote if CV AUC gain ≥ 0.02 and Brier improves.  
- Typical CV AUC on history data is in the 0.65–0.75 range (see MLflow runs and `artifacts/training_meta.joblib`).  
- **Drift:** PSI on key numeric features. Warn ≥ 0.10, act ≥ 0.25. Decision logged in `artifacts/drift_report.joblib`.  
- **What the system cannot do:** it does not predict the type or cost of the repair, it excludes the most recent 14 days (outcome unknown), and it must not be used to judge drivers.

## Core requirements checklist

| # | Requirement | How it is met |
|---|-------------|----------------|
| 1 | Reproducible repo | `requirements.txt` + this README |
| 2 | Ingestion | `src/ingest.py` with retries and logging |
| 3 | Preprocessing | Single sklearn Pipeline in `src/features.py` |
| 4 | Validation + versioning | `src/validate.py` fails loudly; data versioned via DVC or git |
| 5 | Evaluation & promotion | Baseline + CV + written rule in `src/train.py`, tracked in MLflow |
| 6 | Serving | FastAPI in `src/serve.py` with schema validation and API key |
| 7 | Tests & CI | `tests/` + `.github/workflows/ci.yml` |
| 8 | Orchestrated pipeline | `src/pipeline.py` (simple end-to-end script) |
| 9 | Drift & decision | `src/drift.py` + alert rule + promotion decision |
| 10 | Model card & threat model | `docs/model_card.md` |

## Extra (required for pairs)

**Explainability:** feature importances from the logistic regression coefficients are available after training (see MLflow run or extract from `artifacts/champion.joblib`). Top drivers are typically high harsh-brake count, high days/km since service, and elevated engine temperature — consistent with domain expectation.

## AI disclosure

Tools used: Grok (xAI) assisted with scaffolding the pipeline structure, writing boilerplate, and drafting the model card. All logic, promotion rules, and validation decisions were reviewed and finalized by the team. No API keys were committed.

## My part (each partner writes 2–3 sentences)

**Nomaan:** Built the ingestion, validation, feature pipeline, training/promotion logic, drift checks, and serving API. Learned from partner about [add what you learned].

**Partner:** [Partner writes their paragraph here.]

## Data

Original files are in the course repo (`project/data/history` and `project/data/batches`). Do not edit them. Cleaned copies are produced by the pipeline. Driver names are dropped immediately and never used as features.
