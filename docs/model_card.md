# Model Card — Fleet Unplanned Repair Prediction

**Model:** Logistic Regression (champion). Predicts probability that a vehicle needs an unplanned repair in the next 14 days.  
**Version:** 1.0  
**Baseline:** constant positive-rate predictor (AUC 0.50). Champion CV AUC typically 0.65–0.75 on history data.

## Intended use
Maintenance planners use the score to prioritize which vehicles to schedule for service before they break down.  
**Must not be used for:** evaluating individual driver performance, disciplinary decisions, or any personnel-related action.

## Data
- Source: synthetic fleet data (Jan–Jun 2025 history + monthly batches).  
- Size: ~200 vehicles, daily telemetry.  
- Known problems: missing readings, impossible values, duplicate rows, column format drift across batches. Handled by validation + cleaning rules (see README).  
- Driver names are treated as PII and are dropped before any feature engineering; they never appear in logs, features, or this card.

## Limits
- Performance is weaker on rare vehicle types and on vehicles with very little history.  
- AUC does not capture the cost of false positives (unnecessary service) versus false negatives (missed breakdowns).  
- Rows in the last 14 days of any batch are excluded from training because their outcome is not yet known.

## PII and privacy
Driver names exist in the raw telemetry. They are removed in `clean_telemetry` and are never used as features or logged.

## Bias and fairness risks
Depot, vehicle type, and fuel type are features. Differences in repair rates across depots may reflect operational differences rather than model bias; we report subgroup metrics in the extras analysis. No sensitive demographic attributes are present.

## Threat model
- **Bad input:** API validates schema and ranges; invalid requests return 422.  
- **Stolen model:** model file is local; API requires an API key.  
- **Leaked key:** key is read from environment variable, not committed.  
- **Poisoned data:** validation fails loudly on missing columns or negative odometer; promotion rule requires a minimum AUC gain over baseline.

## Monitoring
PSI on key numeric features. Warn at 0.10, act at 0.25. Decision (retrain / wait / fix data) is logged with the alert rule and the promotion rule.
