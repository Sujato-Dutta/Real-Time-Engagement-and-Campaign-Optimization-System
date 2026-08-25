import pytest
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from src.engagement.models.calibrate import compute_ece, PlattCalibrator, IsotonicCalibrator, compare_calibrations

def test_compute_ece_perfect():
    # Perfect calibration: predicted 0.5 with 50% positive rate
    y_true = np.array([0, 1, 0, 1, 0, 1])
    y_prob = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    ece = compute_ece(y_true, y_prob, n_bins=5)
    assert ece == pytest.approx(0.0, abs=1e-4)

def test_compare_calibrations():
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(200, 4), columns=[f"f{i}" for i in range(4)])
    y = pd.Series((X["f0"] + X["f1"] > 0).astype(int))

    model = LogisticRegression()
    model.fit(X.iloc[:100], y.iloc[:100])

    X_val = X.iloc[100:]
    y_val = y.iloc[100:]

    calib_res = compare_calibrations(model, X_val, y_val)
    assert "uncalibrated" in calib_res
    assert "sigmoid" in calib_res
    assert "isotonic" in calib_res
    assert "best_method" in calib_res
    assert calib_res["best_method"] in ["uncalibrated", "sigmoid", "isotonic"]

def test_platt_and_isotonic_calibrators():
    y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    raw_probs = np.array([0.2, 0.3, 0.7, 0.8, 0.1, 0.9, 0.4, 0.6])

    platt = PlattCalibrator().fit(raw_probs, y_true)
    sig_p = platt.predict_proba(raw_probs)
    assert len(sig_p) == len(raw_probs)
    assert (sig_p >= 0.0).all() and (sig_p <= 1.0).all()

    iso = IsotonicCalibrator().fit(raw_probs, y_true)
    iso_p = iso.predict_proba(raw_probs)
    assert len(iso_p) == len(raw_probs)
    assert (iso_p >= 0.0).all() and (iso_p <= 1.0).all()
