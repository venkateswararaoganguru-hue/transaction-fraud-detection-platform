import pytest

from fraud_platform.model import train_model

RISKY = {
    "amount": 4200.0, "hour": 2, "txns_last_hour": 8, "txns_last_24h": 22,
    "beneficiary_risk": 0.92, "account_age_days": 30,
    "channel": "online", "is_new_beneficiary": True,
}
BENIGN = {
    "amount": 42.0, "hour": 13, "txns_last_hour": 0, "txns_last_24h": 2,
    "beneficiary_risk": 0.08, "account_age_days": 2400,
    "channel": "mobile", "is_new_beneficiary": False,
}


@pytest.fixture(scope="module")
def model():
    return train_model(n_rows=20_000, seed=42)


def test_training_beats_trivial_baseline(model):
    metrics = model.metrics
    # A trivial ranker scores PR-AUC ~= prevalence (~0.01).
    assert metrics["pr_auc"] > 10 * metrics["trivial_baseline_pr_auc"]
    assert metrics["pr_auc"] > 0.5
    assert 0.5 < metrics["roc_auc"] <= 1.0
    assert 0.0 < metrics["threshold"] < 1.0
    assert metrics["test_fraud_rows"] > 0


def test_risky_transaction_scores_above_benign(model):
    risky = model.score_one(RISKY)
    benign = model.score_one(BENIGN)
    for result in (risky, benign):
        assert 0.0 <= result["fraud_probability"] <= 1.0
        assert 0.0 <= result["risk_score"] <= 1.0
        assert 0.0 <= result["anomaly_score"] <= 1.0
    assert risky["risk_score"] > benign["risk_score"]
    assert risky["flagged"] is True
    assert benign["flagged"] is False


def test_explanation_returns_ranked_positive_factors(model):
    result = model.score_one(RISKY)
    factors = result["top_factors"]
    assert factors, "expected at least one contributing factor"
    contributions = [factor["contribution"] for factor in factors]
    assert contributions == sorted(contributions, reverse=True)
    assert all(value > 0 for value in contributions)
    assert result["explanation_method"] == "occlusion_vs_training_median"
