import pandas as pd
import numpy as np
from typing import Dict, Any
from src.engagement.evaluation.metrics import compute_all_metrics, measure_inference_latency
from src.engagement.evaluation.plots import plot_roc_pr_curves, plot_confusion_matrix, plot_calibration_curves
from src.engagement.utils.constants import CTR_TARGET, ALL_MODEL_FEATURES
from src.engagement.utils.logging import logger

def evaluate_ctr_test(model_package: Dict[str, Any], test_df: pd.DataFrame) -> Dict[str, Any]:
    """Perform untouched final test evaluation for the CTR model."""
    model = model_package["model"]
    threshold = model_package.get("threshold", 0.5)

    X_test = test_df[ALL_MODEL_FEATURES]
    y_test = test_df[CTR_TARGET].values

    logger.info(f"Evaluating CTR model on untouched test set ({len(X_test)} samples)...")
    probs = model.predict_proba(X_test)[:, 1]

    # Metrics
    metrics = compute_all_metrics(y_test, probs, threshold=threshold)
    latency = measure_inference_latency(model, X_test.iloc[:100], n_iterations=50)

    # Plots
    plot_roc_pr_curves(y_test, probs, model_name="CTR_Test")
    y_pred = (probs >= threshold).astype(int)
    plot_confusion_matrix(y_test, y_pred, model_name="CTR_Test")

    # Calibration comparison plot if uncalibrated/sigmoid/isotonic probabilities available
    plot_calibration_curves(y_test, {"calibrated": probs}, model_name="CTR_Test")

    results = {
        "metrics": metrics,
        "latency": latency,
        "test_samples": int(len(test_df)),
        "predicted_probs": probs
    }

    logger.info(f"CTR Test ROC-AUC: {metrics['roc_auc']:.4f}, PR-AUC: {metrics['pr_auc']:.4f}, F1: {metrics['f1']:.4f}, Brier: {metrics['brier_score']:.5f}, p95: {latency['p95_ms']:.2f}ms")
    return results
