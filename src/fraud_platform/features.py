"""Feature engineering shared by training and serving.

A single ``build_features`` implementation is used for both paths so there is
no train/serve skew in this codebase.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud_platform.data import CHANNELS

RAW_FIELDS = (
    "amount",
    "hour",
    "txns_last_hour",
    "txns_last_24h",
    "beneficiary_risk",
    "account_age_days",
    "channel",
    "is_new_beneficiary",
)

FEATURE_NAMES = (
    "log_amount",
    "hour_sin",
    "hour_cos",
    "is_night",
    "txns_last_hour",
    "txns_last_24h",
    "velocity_ratio",
    "beneficiary_risk",
    "log_account_age_days",
    "is_new_account",
    "is_new_beneficiary",
    "amount_x_beneficiary_risk",
    "velocity_x_beneficiary_risk",
    *(f"channel_{channel}" for channel in CHANNELS),
)


def build_features(frame: pd.DataFrame) -> np.ndarray:
    """Convert raw transaction rows to the model's numeric feature matrix."""
    missing = [field for field in RAW_FIELDS if field not in frame.columns]
    if missing:
        raise ValueError(f"missing required fields: {missing}")

    amount = frame["amount"].astype(float).clip(lower=0.0)
    hour = frame["hour"].astype(float) % 24
    txns_hour = frame["txns_last_hour"].astype(float).clip(lower=0.0)
    txns_day = frame["txns_last_24h"].astype(float).clip(lower=0.0)
    risk = frame["beneficiary_risk"].astype(float).clip(0.0, 1.0)
    age = frame["account_age_days"].astype(float).clip(lower=1.0)
    new_beneficiary = frame["is_new_beneficiary"].astype(float)

    columns = [
        np.log1p(amount),
        np.sin(2 * np.pi * hour / 24),
        np.cos(2 * np.pi * hour / 24),
        ((hour < 5) | (hour >= 23)).astype(float),
        txns_hour,
        txns_day,
        txns_hour / (txns_day + 1.0),
        risk,
        np.log1p(age),
        (age < 90).astype(float),
        new_beneficiary,
        np.log1p(amount) * risk,
        txns_hour * risk,
    ]
    for channel in CHANNELS:
        columns.append((frame["channel"] == channel).astype(float))

    matrix = np.column_stack([np.asarray(col, dtype=float) for col in columns])
    if matrix.shape[1] != len(FEATURE_NAMES):  # defensive: keep names honest
        raise RuntimeError("feature matrix / FEATURE_NAMES mismatch")
    return matrix
