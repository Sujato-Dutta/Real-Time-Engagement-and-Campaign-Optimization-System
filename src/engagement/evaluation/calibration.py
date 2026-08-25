import numpy as np
from sklearn.calibration import calibration_curve
from typing import Dict, List, Tuple

def get_calibration_curve_data(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Dict[str, List[float]]:
    """Compute true vs predicted fractions for calibration plots."""
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")
    return {
        "prob_true": [float(v) for v in prob_true],
        "prob_pred": [float(v) for v in prob_pred]
    }
