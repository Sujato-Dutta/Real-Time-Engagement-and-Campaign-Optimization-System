import pytest
import numpy as np
from src.engagement.evaluation.metrics import compute_all_metrics, measure_inference_latency

def test_compute_all_metrics():
    y_true = np.array([0, 1, 0, 1, 1, 0, 0, 1])
    y_prob = np.array([0.1, 0.9, 0.2, 0.8, 0.7, 0.3, 0.4, 0.6])

    metrics = compute_all_metrics(y_true, y_prob, threshold=0.5)

    assert "roc_auc" in metrics
    assert "pr_auc" in metrics
    assert "brier_score" in metrics
    assert "ece" in metrics
    assert "f1" in metrics
    assert metrics["roc_auc"] > 0.9
    assert metrics["f1"] == pytest.approx(1.0)
    assert metrics["brier_score"] >= 0.0
    assert metrics["ece"] >= 0.0

def test_measure_inference_latency():
    class DummyModel:
        def predict_proba(self, X):
            return np.ones((len(X), 2)) * 0.5

    dummy = DummyModel()
    X_sample = np.zeros((10, 5))
    lat = measure_inference_latency(dummy, X_sample, n_iterations=20)

    assert "p50_ms" in lat
    assert "p95_ms" in lat
    assert lat["p95_ms"] >= lat["p50_ms"]
