import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss
from typing import Dict, Any, Tuple
from src.engagement.utils.logging import logger

def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE)."""
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(y_true)

    for i in range(n_bins):
        bin_mask = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i + 1])
        if i == n_bins - 1:
            bin_mask = (y_prob >= bin_edges[i]) & (y_prob <= bin_edges[i + 1])

        bin_count = np.sum(bin_mask)
        if bin_count > 0:
            bin_acc = np.mean(y_true[bin_mask])
            bin_conf = np.mean(y_prob[bin_mask])
            ece += (bin_count / n) * np.abs(bin_acc - bin_conf)

    return float(ece)

def evaluate_calibration(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Dict[str, float]:
    """Compute Brier Score, Log Loss, and ECE."""
    y_prob_clipped = np.clip(y_prob, 1e-7, 1.0 - 1e-7)
    return {
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob_clipped)),
        "ece": compute_ece(y_true, y_prob, n_bins=n_bins)
    }

class PlattCalibrator:
    """Platt / Sigmoid probability scaling."""
    def __init__(self):
        self.lr = LogisticRegression(solver="lbfgs", C=1.0)

    def fit(self, probs: np.ndarray, y: np.ndarray):
        eps = 1e-6
        clipped = np.clip(probs, eps, 1.0 - eps)
        logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
        self.lr.fit(logits, y)
        return self

    def predict_proba(self, probs: np.ndarray) -> np.ndarray:
        eps = 1e-6
        clipped = np.clip(probs, eps, 1.0 - eps)
        logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
        return self.lr.predict_proba(logits)[:, 1]

class IsotonicCalibrator:
    """Non-parametric Isotonic regression calibration."""
    def __init__(self):
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)

    def fit(self, probs: np.ndarray, y: np.ndarray):
        self.iso.fit(probs, y)
        return self

    def predict_proba(self, probs: np.ndarray) -> np.ndarray:
        return np.clip(self.iso.predict(probs), 0.0, 1.0)

class CalibratedPipelineWrapper:
    """Wraps an ML Pipeline and its post-hoc probability calibrator."""
    def __init__(self, base_pipeline: Any, calibrator: Any, method_name: str = "none"):
        self.base_pipeline = base_pipeline
        self.calibrator = calibrator
        self.method_name = method_name
        self.classes_ = getattr(base_pipeline, "classes_", np.array([0, 1]))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raw_probs = self.base_pipeline.predict_proba(X)[:, 1]
        if self.calibrator is None or self.method_name == "none":
            cal_probs = raw_probs
        else:
            cal_probs = self.calibrator.predict_proba(raw_probs)
        cal_probs = np.clip(cal_probs, 1e-7, 1.0 - 1e-7)
        return np.vstack([1.0 - cal_probs, cal_probs]).T

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        probs = self.predict_proba(X)[:, 1]
        return (probs >= threshold).astype(int)

def compare_calibrations(
    base_model: Any,
    X_val: pd.DataFrame,
    y_val: pd.Series
) -> Dict[str, Any]:
    """Compare Uncalibrated, Platt/Sigmoid, and Isotonic calibrations."""
    uncal_raw_probs = base_model.predict_proba(X_val)[:, 1]
    uncal_metrics = evaluate_calibration(y_val.values, uncal_raw_probs)
    uncal_model = CalibratedPipelineWrapper(base_model, None, method_name="none")

    # 1. Platt Sigmoid
    platt = PlattCalibrator().fit(uncal_raw_probs, y_val.values)
    sig_probs = platt.predict_proba(uncal_raw_probs)
    sig_metrics = evaluate_calibration(y_val.values, sig_probs)
    sig_model = CalibratedPipelineWrapper(base_model, platt, method_name="sigmoid")

    # 2. Isotonic
    iso = IsotonicCalibrator().fit(uncal_raw_probs, y_val.values)
    iso_probs = iso.predict_proba(uncal_raw_probs)
    iso_metrics = evaluate_calibration(y_val.values, iso_probs)
    iso_model = CalibratedPipelineWrapper(base_model, iso, method_name="isotonic")

    results = {
        "uncalibrated": {
            "model": uncal_model,
            "metrics": uncal_metrics,
            "probs": uncal_raw_probs
        },
        "sigmoid": {
            "model": sig_model,
            "metrics": sig_metrics,
            "probs": sig_probs
        },
        "isotonic": {
            "model": iso_model,
            "metrics": iso_metrics,
            "probs": iso_probs
        }
    }

    # Select best based on lowest Brier score + lowest ECE
    scores = {
        "uncalibrated": uncal_metrics["brier_score"] + uncal_metrics["ece"],
        "sigmoid": sig_metrics["brier_score"] + sig_metrics["ece"],
        "isotonic": iso_metrics["brier_score"] + iso_metrics["ece"]
    }
    best_method = min(scores, key=scores.get)
    results["best_method"] = best_method
    results["best_model"] = results[best_method]["model"]

    logger.info(f"Calibration Comparison - Uncalibrated Brier: {uncal_metrics['brier_score']:.5f} (ECE: {uncal_metrics['ece']:.4f}), Sigmoid: {sig_metrics['brier_score']:.5f} (ECE: {sig_metrics['ece']:.4f}), Isotonic: {iso_metrics['brier_score']:.5f} (ECE: {iso_metrics['ece']:.4f})")
    logger.info(f"Selected best calibration method: '{best_method}'")
    return results
