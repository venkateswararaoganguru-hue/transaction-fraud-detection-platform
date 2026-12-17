# Architecture

Real-time fraud scoring as a portfolio implementation on **synthetic
data only** — no employer code, data, or metrics. Every number in the
README comes from the seeded synthetic run and is reproducible with
the training CLI.

## Data flow

```text
generate_transactions (seeded, ~1% fraud, time-ordered)
        │
        ▼
build_features ── one implementation, shared by training and serving
        │
        ├──► HistGradientBoostingClassifier (balanced sample weights)
        └──► IsolationForest (fit on legitimate rows only)
                        │
                        ▼
              blended risk score (0.85 supervised + 0.15 anomaly)
                        │
        threshold: max F1 on the validation window only
                        │
                        ▼
        FastAPI /health /score /score/batch  +  occlusion explanations
```

## Components

| Module | Responsibility |
|---|---|
| `src/fraud_platform/data.py` | Seeded synthetic generator: amount, hour, velocity, beneficiary risk, account age, channel, new-beneficiary flag. About a third of fraud rows mimic legitimate behaviour so the task is not trivially separable. |
| `src/fraud_platform/features.py` | Log amount, cyclical hour encoding, night flag, velocity ratio, young-account flag, risk interactions, channel one-hot. |
| `src/fraud_platform/model.py` | Chronological 70/15/15 `time_split`, balanced sample weights, `FraudModel` ensemble, validation-window threshold selection, occlusion attribution. |
| `src/fraud_platform/api.py` | FastAPI scoring service with pydantic range/enum validation; batch scoring up to 100 transactions. |
| `src/fraud_platform/cli.py` | `train` command that fits the model and prints/writes evaluation metrics. |

## Design decisions

- **PR-AUC first, accuracy never.** At ~1% prevalence, "always
  legitimate" is ~99% accurate and catches nothing. Metrics are
  reported against the trivial prevalence baseline.
- **Time-based split, threshold on validation.** The alert threshold
  maximises F1 on the validation window and is only then applied to
  the held-out test window — no threshold peeking at test data.
- **No train/serve skew by construction.** Training and the API call
  the same `build_features`, so feature logic cannot diverge.
- **Two models, different failure modes.** The supervised classifier
  learns labelled fraud patterns; the IsolationForest, fit only on
  legitimate rows, flags behaviour absent from labelled fraud. The
  blend weights are explicit constants, not tuned magic.
- **Honest explanations.** Occlusion attribution (replace a field
  group with its training median/mode, measure the score drop) is
  labelled as occlusion — not SHAP, which is the production upgrade.

## Limitations

- The API trains on synthetic data at first use; production would
  load a versioned registry artifact with rollback.
- scikit-learn's HistGradientBoosting stands in for the
  XGBoost/LightGBM slot; XGBoost is not used in this repo.
- Synthetic fraud patterns are invented; PR-AUC here validates the
  pipeline and evaluation discipline, not real-world detection rates.
- No label-delay handling, case management, or analyst feedback loop —
  all required before anything like this touches real transactions.
