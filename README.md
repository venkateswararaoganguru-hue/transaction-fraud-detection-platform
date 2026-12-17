# Transaction Fraud Detection Platform

Real-time transaction fraud scoring that combines a supervised classifier with
an unsupervised anomaly detector, serves explainable risk scores over a
FastAPI API, and evaluates honestly under class imbalance (~1% fraud) with a
time-based split.

> **Honest scope:** this is a portfolio implementation built by
> [Venkateswararao Ganguru](https://github.com/venkateswararaoganguru-hue)
> using **synthetic data only**. It is not employer code or data, and none of
> the numbers below are production or employer results — they come from the
> seeded synthetic run documented in [Evaluation](#evaluation), which you can
> reproduce with one command.

## Problem

Fraud is rare (~1% of transactions here), labels arrive late, and a model that
looks accurate can still be useless: predicting "legitimate" for everything is
~99% accurate and catches nothing. This project therefore optimises and
reports ranking quality under imbalance (PR-AUC first), picks its alert
threshold on a validation window rather than the test set, and returns the
main reasons behind every score so an analyst can triage alerts.

## Architecture

```mermaid
flowchart LR
    A[Synthetic transaction<br/>generator, seeded] --> B[Feature engineering<br/>shared train/serve code]
    B --> C[HistGradientBoosting<br/>balanced sample weights]
    B --> D[IsolationForest<br/>fit on legitimate rows]
    C --> E[Blended risk score<br/>0.85 supervised + 0.15 anomaly]
    D --> E
    E --> F[Threshold selected on<br/>validation window, max F1]
    F --> G[FastAPI service<br/>/health /score /score/batch]
    G --> H[Occlusion explanations<br/>top contributing factors]
```

## What's implemented

- **Synthetic data generator** (`src/fraud_platform/data.py`) — seeded,
  time-ordered transactions with amount, hour of day, velocity
  (`txns_last_hour`, `txns_last_24h`), beneficiary risk, account age, channel
  and new-beneficiary flag; ~1% labelled fraud. About a third of fraud rows
  deliberately mimic legitimate behaviour, so the task is not trivially
  separable and perfect scores are not achievable by construction.
- **Feature engineering** (`features.py`) — log amount, cyclical hour encoding,
  night flag, velocity ratio, young-account flag, amount/velocity ×
  beneficiary-risk interactions, channel one-hot. One implementation is shared
  by training and serving, so there is no train/serve skew in this codebase.
- **Imbalance handling** — balanced sample weights for the classifier;
  PR-AUC reported against the trivial prevalence baseline.
- **Two-model ensemble** (`model.py`) — scikit-learn
  `HistGradientBoostingClassifier` (supervised) plus `IsolationForest`
  (unsupervised, fit on legitimate training rows only) for patterns absent
  from labelled fraud. scikit-learn keeps installation light; in production
  the supervised slot is where XGBoost/LightGBM would be benchmarked and
  swapped in behind the same scoring contract — XGBoost is **not** used here.
- **Time-based evaluation** — chronological 70/15/15 train/validation/test
  split; the alert threshold maximises F1 on validation and is only then
  applied to the held-out test window.
- **Explainable scores** — occlusion attribution: each raw field group is
  replaced with its training median/mode and the resulting drop in risk score
  is reported as that factor's contribution. This is an occlusion method, not
  SHAP (SHAP is the natural production upgrade for tree models).
- **FastAPI service** (`api.py`) — `GET /health`, `POST /score`,
  `POST /score/batch` (up to 100 transactions), with pydantic range/enum
  validation. The model trains on synthetic data at first use
  (`FRAUD_TRAIN_ROWS` to change the size); production would load a versioned
  registry artifact instead.
- **Training CLI** (`cli.py`), **pytest suite** (`tests/`), **Dockerfile**,
  `pyproject.toml`.

## Quickstart

```bash
git clone https://github.com/venkateswararaoganguru-hue/transaction-fraud-detection-platform
cd transaction-fraud-detection-platform
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .

# Train on synthetic data and print evaluation metrics
python -m fraud_platform.cli train --rows 20000 --seed 42 --output metrics.json

# Run the tests
pytest -q

# Serve the API (interactive docs at http://127.0.0.1:8000/docs)
uvicorn fraud_platform.api:app --host 0.0.0.0 --port 8000
```

Or with Docker:

```bash
docker build -t fraud-platform .
docker run --rm -p 8000:8000 fraud-platform
```

## API example

```bash
curl -X POST http://127.0.0.1:8000/score \
  -H 'Content-Type: application/json' \
  -d '{"amount": 249.99, "hour": 2, "txns_last_hour": 6, "txns_last_24h": 18,
       "beneficiary_risk": 0.85, "account_age_days": 45,
       "channel": "online", "is_new_beneficiary": true}'
```

Response from the seeded model described below:

```json
{
  "fraud_probability": 0.8952,
  "anomaly_score": 0.9811,
  "risk_score": 0.9081,
  "threshold": 0.5803,
  "flagged": true,
  "top_factors": [
    {"factor": "transaction_velocity", "contribution": 0.3684},
    {"factor": "account_age", "contribution": 0.3606},
    {"factor": "beneficiary_risk", "contribution": 0.1013}
  ],
  "explanation_method": "occlusion_vs_training_median"
}
```

Note: because the classifier is trained with balanced sample weights,
`fraud_probability` is a ranking score in [0, 1], not a calibrated
probability of fraud. Calibration (e.g. isotonic regression on a validation
window) is required before using it for expected-loss decisions.

## Evaluation

Reproduce with:

```bash
python -m fraud_platform.cli train --rows 20000 --seed 42
```

Actual output of that run (synthetic data, seed 42):

| Metric | Value |
|---|---|
| Rows generated | 20,000 |
| Observed fraud rate | 1.07% |
| Split | time-ordered 70/15/15 train/validation/test |
| Threshold (max F1 on validation) | 0.5803 |
| Test rows / test fraud rows | 3,000 / 42 |
| **PR-AUC** | **0.5715** |
| ROC-AUC | 0.8010 |
| Precision @ threshold | 0.7188 |
| Recall @ threshold | 0.5476 |
| F1 @ threshold | 0.6216 |
| Trivial baseline PR-AUC (prevalence) | 0.0140 |

How to read this: PR-AUC of 0.57 against a 0.014 prevalence baseline means the
ranking concentrates fraud near the top far better than chance — the right
headline metric at 1% prevalence, where ROC-AUC (0.80) flatters. At the
F1-chosen threshold roughly 72% of alerts are real fraud and about 55% of
fraud is caught; the missed fraud is largely the deliberately
legitimate-looking synthetic segment. In a real deployment the threshold would
be set from alert-review capacity and the cost ratio of missed fraud to false
alarms, not from F1 alone. These figures describe this synthetic generator,
not any real portfolio.

## Production scale-out design (not implemented here)

The following is the design this codebase is shaped to grow into; none of it
is claimed as built:

- **Streaming ingestion:** Kafka topics for transactions, with velocity and
  beneficiary features maintained in a low-latency feature store so online
  features match offline training features point-in-time.
- **Batch training:** scheduled retraining on a lakehouse platform (e.g.
  Databricks) with experiment tracking and a model registry (e.g. MLflow),
  champion/challenger evaluation on the most recent labelled window, and
  promotion gates on PR-AUC and precision at fixed alert volume.
- **Serving:** the FastAPI container on Kubernetes (e.g. AKS) behind an API
  gateway, autoscaled, loading a pinned registry artifact; shadow scoring
  before each promotion.
- **Monitoring & drift:** score-distribution and feature-drift checks
  (PSI/KS), delayed-label performance tracking, alert-outcome feedback into
  training labels, and automatic retraining triggers when drift or
  precision decay crosses agreed limits.
- **Explainability & case management:** SHAP values for the tree model stored
  with each alert, feeding an analyst queue ordered by risk score and amount
  at risk.

## Limitations

- Synthetic distributions are hand-designed; real fraud signals, label delay
  and adversarial adaptation are absent.
- Scores are uncalibrated (see note above); the 0.85/0.15 ensemble blend is a
  fixed heuristic, not a learned stacker.
- Occlusion explanations are faithful to this model but coarser than SHAP and
  cost one extra scoring pass per field group.
- The API trains at startup for demo convenience; it has no auth, rate
  limiting, persistence or audit logging.

## Author

Venkateswararao Ganguru — Senior AI/ML Engineer.
More projects: https://github.com/venkateswararaoganguru-hue
