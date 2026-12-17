"""Supervised + anomaly fraud scoring with occlusion explanations.

Model stack (all scikit-learn, to keep installation light):
- ``HistGradientBoostingClassifier`` trained with balanced sample weights to
  handle the ~1% positive rate. In a production deployment this slot is where
  XGBoost/LightGBM would typically be benchmarked and swapped in; the
  feature/scoring contract here would not change.
- ``IsolationForest`` fitted on legitimate training rows only, contributing
  an unsupervised anomaly signal for patterns absent from labelled fraud.

The blended ``risk_score`` is 0.85 * supervised probability + 0.15 * anomaly
score (min-max normalised on the training split). Explanations use occlusion:
each raw field group is replaced with its training median/mode and the drop in
risk score is reported. That is an occlusion attribution, not SHAP.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from fraud_platform.data import generate_transactions
from fraud_platform.features import RAW_FIELDS, build_features

SUPERVISED_WEIGHT = 0.85
ANOMALY_WEIGHT = 0.15

# Raw-field groups occluded together for explanations.
EXPLANATION_GROUPS: dict[str, tuple[str, ...]] = {
    "amount": ("amount",),
    "hour_of_day": ("hour",),
    "transaction_velocity": ("txns_last_hour", "txns_last_24h"),
    "beneficiary_risk": ("beneficiary_risk",),
    "account_age": ("account_age_days",),
    "channel": ("channel",),
    "new_beneficiary": ("is_new_beneficiary",),
}


def time_split(
    frame: pd.DataFrame,
    train_frac: float = 0.70,
    validation_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a time-ordered frame into train / validation / test slices."""
    ordered = frame.sort_values("timestamp").reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * train_frac)
    validation_end = train_end + int(n * validation_frac)
    return (
        ordered.iloc[:train_end],
        ordered.iloc[train_end:validation_end],
        ordered.iloc[validation_end:],
    )


def _balanced_sample_weights(labels: np.ndarray) -> np.ndarray:
    positives = max(int(labels.sum()), 1)
    negatives = max(len(labels) - positives, 1)
    return np.where(labels == 1, len(labels) / (2 * positives),
                    len(labels) / (2 * negatives))


@dataclass
class FraudModel:
    classifier: HistGradientBoostingClassifier
    anomaly_detector: IsolationForest
    anomaly_min: float
    anomaly_max: float
    threshold: float
    baseline: dict[str, Any]  # training median/mode per raw field
    metrics: dict[str, Any] = field(default_factory=dict)

    def _anomaly_score(self, features: np.ndarray) -> np.ndarray:
        # decision_function: higher = more normal. Invert and normalise.
        raw = -self.anomaly_detector.decision_function(features)
        span = max(self.anomaly_max - self.anomaly_min, 1e-9)
        return np.clip((raw - self.anomaly_min) / span, 0.0, 1.0)

    def score_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return probability, anomaly score, blended risk and decision."""
        features = build_features(frame)
        probability = self.classifier.predict_proba(features)[:, 1]
        anomaly = self._anomaly_score(features)
        risk = SUPERVISED_WEIGHT * probability + ANOMALY_WEIGHT * anomaly
        return pd.DataFrame(
            {
                "fraud_probability": np.clip(probability, 0.0, 1.0),
                "anomaly_score": anomaly,
                "risk_score": np.clip(risk, 0.0, 1.0),
                "flagged": risk >= self.threshold,
            },
            index=frame.index,
        )

    def explain_row(self, row: dict[str, Any], top_k: int = 3) -> list[dict[str, Any]]:
        """Occlusion attribution: score drop when a field group is baselined."""
        base_frame = pd.DataFrame([row])
        base_risk = float(self.score_frame(base_frame)["risk_score"].iloc[0])
        contributions = []
        for group, fields in EXPLANATION_GROUPS.items():
            occluded = dict(row)
            for name in fields:
                occluded[name] = self.baseline[name]
            occluded_risk = float(
                self.score_frame(pd.DataFrame([occluded]))["risk_score"].iloc[0]
            )
            contributions.append(
                {"factor": group, "contribution": round(base_risk - occluded_risk, 4)}
            )
        contributions.sort(key=lambda item: item["contribution"], reverse=True)
        return [item for item in contributions if item["contribution"] > 0][:top_k]

    def score_one(self, transaction: dict[str, Any]) -> dict[str, Any]:
        scores = self.score_frame(pd.DataFrame([transaction])).iloc[0]
        return {
            "fraud_probability": round(float(scores["fraud_probability"]), 4),
            "anomaly_score": round(float(scores["anomaly_score"]), 4),
            "risk_score": round(float(scores["risk_score"]), 4),
            "threshold": round(float(self.threshold), 4),
            "flagged": bool(scores["flagged"]),
            "top_factors": self.explain_row(transaction),
            "explanation_method": "occlusion_vs_training_median",
        }


def _select_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Pick the threshold maximising F1 on the validation slice."""
    candidates = np.unique(np.quantile(scores, np.linspace(0.80, 0.999, 200)))
    best_threshold, best_f1 = 0.5, -1.0
    for candidate in candidates:
        f1 = f1_score(labels, scores >= candidate, zero_division=0)
        if f1 > best_f1:
            best_threshold, best_f1 = float(candidate), float(f1)
    return best_threshold


def train_model(
    n_rows: int = 20_000,
    fraud_rate: float = 0.01,
    seed: int = 42,
) -> FraudModel:
    """Generate synthetic data, train, select a threshold, evaluate on test."""
    frame = generate_transactions(n_rows=n_rows, fraud_rate=fraud_rate, seed=seed)
    train, validation, test = time_split(frame)

    x_train, y_train = build_features(train), train["is_fraud"].to_numpy()
    classifier = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.06, max_leaf_nodes=31, random_state=seed
    )
    classifier.fit(x_train, y_train, sample_weight=_balanced_sample_weights(y_train))

    anomaly_detector = IsolationForest(
        n_estimators=150, contamination=fraud_rate, random_state=seed, n_jobs=-1
    )
    anomaly_detector.fit(x_train[y_train == 0])
    raw_anomaly = -anomaly_detector.decision_function(x_train)

    baseline: dict[str, Any] = {}
    for name in RAW_FIELDS:
        if name == "channel":
            baseline[name] = str(train[name].mode().iloc[0])
        elif name == "is_new_beneficiary":
            baseline[name] = bool(train[name].mode().iloc[0])
        else:
            baseline[name] = float(train[name].median())

    model = FraudModel(
        classifier=classifier,
        anomaly_detector=anomaly_detector,
        anomaly_min=float(raw_anomaly.min()),
        anomaly_max=float(raw_anomaly.max()),
        threshold=0.5,
        baseline=baseline,
    )

    validation_scores = model.score_frame(validation)["risk_score"].to_numpy()
    model.threshold = _select_threshold(
        validation["is_fraud"].to_numpy(), validation_scores
    )

    test_scores = model.score_frame(test)["risk_score"].to_numpy()
    y_test = test["is_fraud"].to_numpy()
    predicted = test_scores >= model.threshold
    model.metrics = {
        "data": "synthetic",
        "seed": seed,
        "rows": int(n_rows),
        "fraud_rate_configured": fraud_rate,
        "fraud_rate_observed": round(float(frame["is_fraud"].mean()), 4),
        "split": "time-ordered 70/15/15 train/validation/test",
        "threshold_selected_on": "validation (max F1)",
        "threshold": round(float(model.threshold), 4),
        "test_rows": int(len(test)),
        "test_fraud_rows": int(y_test.sum()),
        "pr_auc": round(float(average_precision_score(y_test, test_scores)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, test_scores)), 4),
        "precision": round(float(precision_score(y_test, predicted, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predicted, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, predicted, zero_division=0)), 4),
        "trivial_baseline_pr_auc": round(float(y_test.mean()), 4),
    }
    return model
