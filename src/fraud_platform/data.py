"""Seeded synthetic transaction generator.

All data in this repository is synthetic. The conditional distributions below
encode plausible fraud signals (night-time activity, velocity bursts, risky
new beneficiaries, young accounts) so the modelling pipeline can be exercised
end to end; they are not fitted to any real portfolio. A minority of fraud
rows deliberately mimic legitimate behaviour, so perfect scores are not
achievable by construction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CHANNELS = ("online", "mobile", "atm", "branch")


def generate_transactions(
    n_rows: int = 20_000,
    fraud_rate: float = 0.01,
    seed: int = 42,
) -> pd.DataFrame:
    """Return a time-ordered synthetic transaction frame.

    Columns: timestamp, amount, hour, txns_last_hour, txns_last_24h,
    beneficiary_risk, account_age_days, channel, is_new_beneficiary,
    is_fraud (label, ~``fraud_rate`` positive).
    """
    if n_rows < 100:
        raise ValueError("n_rows must be at least 100")
    if not 0.0 < fraud_rate < 0.5:
        raise ValueError("fraud_rate must be between 0 and 0.5")

    rng = np.random.default_rng(seed)
    is_fraud = rng.random(n_rows) < fraud_rate
    # Only ~65% of fraud shows the classic pattern below; the rest mimics
    # legitimate behaviour, so the task is not trivially separable.
    shows_pattern = is_fraud & (rng.random(n_rows) < 0.65)

    # Amounts: fraud skews larger with a heavier tail.
    amount = np.where(
        shows_pattern,
        rng.lognormal(mean=6.0, sigma=1.0, size=n_rows),
        rng.lognormal(mean=4.3, sigma=0.9, size=n_rows),
    )

    # Hour of day: legitimate activity peaks in daytime, fraud at night.
    legit_hours = rng.choice(
        24, size=n_rows,
        p=np.array([1, 1, 1, 1, 1, 2, 3, 5, 6, 7, 7, 7,
                    7, 7, 7, 7, 6, 6, 5, 5, 4, 3, 2, 1], dtype=float) / 102,
    )
    fraud_hours = rng.choice(
        24, size=n_rows,
        p=np.array([8, 8, 7, 7, 6, 5, 3, 2, 2, 2, 2, 2,
                    2, 2, 2, 2, 2, 2, 3, 3, 4, 5, 6, 8], dtype=float) / 95,
    )
    hour = np.where(shows_pattern, fraud_hours, legit_hours)

    # Velocity: fraud arrives in bursts.
    txns_last_hour = np.where(
        shows_pattern,
        rng.poisson(4.5, size=n_rows),
        rng.poisson(0.7, size=n_rows),
    )
    txns_last_24h = txns_last_hour + np.where(
        shows_pattern,
        rng.poisson(9.0, size=n_rows),
        rng.poisson(3.0, size=n_rows),
    )

    beneficiary_risk = np.where(
        shows_pattern,
        rng.beta(5.0, 2.0, size=n_rows),
        rng.beta(1.5, 6.0, size=n_rows),
    )
    account_age_days = np.where(
        shows_pattern,
        rng.gamma(shape=1.6, scale=120.0, size=n_rows),
        rng.gamma(shape=3.0, scale=500.0, size=n_rows),
    ).round().clip(min=1)

    channel = np.where(
        shows_pattern,
        rng.choice(CHANNELS, size=n_rows, p=[0.62, 0.28, 0.08, 0.02]),
        rng.choice(CHANNELS, size=n_rows, p=[0.34, 0.41, 0.15, 0.10]),
    )
    is_new_beneficiary = rng.random(n_rows) < np.where(shows_pattern, 0.72, 0.14)

    # Strictly increasing timestamps so time-based splits are meaningful.
    gaps_seconds = rng.exponential(scale=30.0, size=n_rows)
    start = pd.Timestamp("2026-01-01T00:00:00Z")
    timestamp = start + pd.to_timedelta(np.cumsum(gaps_seconds), unit="s")

    frame = pd.DataFrame(
        {
            "timestamp": timestamp,
            "amount": amount.round(2),
            "hour": hour.astype(int),
            "txns_last_hour": txns_last_hour.astype(int),
            "txns_last_24h": txns_last_24h.astype(int),
            "beneficiary_risk": beneficiary_risk.round(4),
            "account_age_days": account_age_days.astype(int),
            "channel": channel,
            "is_new_beneficiary": is_new_beneficiary,
            "is_fraud": is_fraud.astype(int),
        }
    )
    return frame.sort_values("timestamp").reset_index(drop=True)
