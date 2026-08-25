import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from typing import Dict, Any, List, Tuple
from src.engagement.utils.logging import logger

def calculate_psi(reference: np.ndarray, current: np.ndarray, num_buckets: int = 10) -> float:
    """
    Calculate Population Stability Index (PSI) between reference baseline and current batch.
    PSI < 0.1: No significant change.
    0.1 <= PSI < 0.2: Moderate shift.
    PSI >= 0.2: Significant drift.
    """
    reference = reference[~np.isnan(reference)]
    current = current[~np.isnan(current)]

    if len(reference) == 0 or len(current) == 0:
        return 0.0

    # Quantile bin edges based on reference distribution
    percentiles = np.linspace(0, 100, num_buckets + 1)
    bin_edges = np.percentile(reference, percentiles)
    bin_edges = np.unique(bin_edges)

    if len(bin_edges) < 2:
        return 0.0

    ref_counts, _ = np.histogram(reference, bins=bin_edges)
    cur_counts, _ = np.histogram(current, bins=bin_edges)

    # Convert to proportions with smoothing
    ref_props = (ref_counts + 1e-5) / (len(reference) + 1e-5 * len(ref_counts))
    cur_props = (cur_counts + 1e-5) / (len(current) + 1e-5 * len(cur_counts))

    psi_val = np.sum((cur_props - ref_props) * np.log(cur_props / ref_props))
    return float(psi_val)

def calculate_feature_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    features: List[str]
) -> Dict[str, Any]:
    """Calculate PSI and KS-test statistics across specified features."""
    results = {}
    drifted_features = []

    for feat in features:
        if feat not in reference_df.columns or feat not in current_df.columns:
            continue

        ref_vals = pd.to_numeric(reference_df[feat], errors="coerce").dropna().values
        cur_vals = pd.to_numeric(current_df[feat], errors="coerce").dropna().values

        if len(ref_vals) < 10 or len(cur_vals) < 10:
            continue

        psi = calculate_psi(ref_vals, cur_vals)
        ks_stat, ks_pval = ks_2samp(ref_vals, cur_vals)

        # Status
        if psi >= 0.2 or ks_pval < 0.01:
            status = "CRITICAL_DRIFT"
            drifted_features.append(feat)
        elif psi >= 0.1 or ks_pval < 0.05:
            status = "WARNING_DRIFT"
            drifted_features.append(feat)
        else:
            status = "STABLE"

        results[feat] = {
            "psi": float(psi),
            "ks_statistic": float(ks_stat),
            "ks_pvalue": float(ks_pval),
            "status": status,
            "ref_mean": float(np.mean(ref_vals)),
            "cur_mean": float(np.mean(cur_vals)),
        }

    return {
        "features": results,
        "drifted_count": len(drifted_features),
        "drifted_features": drifted_features,
        "overall_status": "DRIFT_DETECTED" if len(drifted_features) > 0 else "HEALTHY"
    }
