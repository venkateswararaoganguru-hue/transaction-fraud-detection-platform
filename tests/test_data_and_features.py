import numpy as np
import pytest

from fraud_platform.data import generate_transactions
from fraud_platform.features import FEATURE_NAMES, build_features
from fraud_platform.model import time_split


def test_generator_shape_imbalance_and_ordering():
    frame = generate_transactions(n_rows=10_000, fraud_rate=0.01, seed=7)
    assert len(frame) == 10_000
    assert frame["timestamp"].is_monotonic_increasing
    # ~1% fraud, with generous sampling tolerance.
    assert 0.004 < frame["is_fraud"].mean() < 0.02
    assert set(frame["channel"]).issubset({"online", "mobile", "atm", "branch"})
    assert frame["hour"].between(0, 23).all()
    assert frame["beneficiary_risk"].between(0, 1).all()


def test_generator_is_seeded_and_reproducible():
    first = generate_transactions(n_rows=500, seed=123)
    second = generate_transactions(n_rows=500, seed=123)
    assert first.equals(second)


def test_generator_rejects_bad_inputs():
    with pytest.raises(ValueError):
        generate_transactions(n_rows=10)
    with pytest.raises(ValueError):
        generate_transactions(fraud_rate=0.9)


def test_build_features_shape_and_finiteness():
    frame = generate_transactions(n_rows=1_000, seed=3)
    matrix = build_features(frame)
    assert matrix.shape == (1_000, len(FEATURE_NAMES))
    assert np.isfinite(matrix).all()


def test_build_features_requires_raw_fields():
    frame = generate_transactions(n_rows=200, seed=3).drop(columns=["amount"])
    with pytest.raises(ValueError, match="amount"):
        build_features(frame)


def test_time_split_is_chronological_and_complete():
    frame = generate_transactions(n_rows=10_000, seed=11)
    train, validation, test = time_split(frame)
    assert len(train) + len(validation) + len(test) == len(frame)
    assert train["timestamp"].max() <= validation["timestamp"].min()
    assert validation["timestamp"].max() <= test["timestamp"].min()
