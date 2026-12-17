import os

os.environ.setdefault("FRAUD_TRAIN_ROWS", "20000")

from fastapi.testclient import TestClient

from fraud_platform.api import app

client = TestClient(app)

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


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_trained"] is True
    assert body["data"] == "synthetic"


def test_score_returns_probability_and_factors():
    response = client.post("/score", json=RISKY)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert 0.0 <= body["risk_score"] <= 1.0
    assert body["flagged"] is True
    assert body["top_factors"]


def test_score_batch():
    response = client.post(
        "/score/batch", json={"transactions": [RISKY, BENIGN]}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert body["results"][0]["risk_score"] > body["results"][1]["risk_score"]


def test_validation_errors():
    assert client.post("/score", json={**RISKY, "hour": 25}).status_code == 422
    assert client.post("/score", json={**RISKY, "amount": -5}).status_code == 422
    assert client.post(
        "/score", json={**RISKY, "beneficiary_risk": 1.5}
    ).status_code == 422
    assert client.post(
        "/score", json={**RISKY, "channel": "carrier-pigeon"}
    ).status_code == 422
    assert client.post("/score/batch", json={"transactions": []}).status_code == 422
