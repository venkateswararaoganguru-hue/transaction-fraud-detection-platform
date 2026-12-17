"""Edge cases for batch-size limits on the scoring API."""

import os

os.environ.setdefault("FRAUD_TRAIN_ROWS", "20000")

from fastapi.testclient import TestClient

from fraud_platform.api import app

client = TestClient(app)

BENIGN = {
    "amount": 42.0, "hour": 13, "txns_last_hour": 0, "txns_last_24h": 2,
    "beneficiary_risk": 0.08, "account_age_days": 2400,
    "channel": "mobile", "is_new_beneficiary": False,
}


def test_batch_over_limit_is_rejected():
    response = client.post(
        "/score/batch", json={"transactions": [BENIGN] * 101}
    )
    assert response.status_code == 422


def test_single_item_batch_scores():
    response = client.post("/score/batch", json={"transactions": [BENIGN]})
    assert response.status_code == 200
    assert response.json()["count"] == 1
