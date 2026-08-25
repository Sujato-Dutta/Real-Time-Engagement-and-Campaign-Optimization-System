import pandas as pd
import numpy as np
from typing import Dict, Any
from src.engagement.evaluation.metrics import compute_all_metrics, measure_inference_latency
from src.engagement.evaluation.plots import plot_roc_pr_curves, plot_confusion_matrix, plot_calibration_curves
from src.engagement.utils.constants import CTR_TARGET, CVR_TARGET, ALL_MODEL_FEATURES
from src.engagement.utils.logging import logger

def evaluate_cvr_test(model_package: Dict[str, Any], test_df: pd.DataFrame) -> Dict[str, Any]:
    """Perform untouched final test evaluation for the CVR model (evaluated on clicked impressions)."""
    model = model_package["model"]
    threshold = model_package.get("threshold", 0.5)

    test_clicked = test_df[test_df[CTR_TARGET] == 1].copy().reset_index(drop=True)
    X_test = test_clicked[ALL_MODEL_FEATURES]
    y_test = test_clicked[CVR_TARGET].values

    logger.info(f"Evaluating CVR model on untouched clicked test set ({len(X_test)} samples)...")
    probs = model.predict_proba(X_test)[:, 1]

    # Metrics
    metrics = compute_all_metrics(y_test, probs, threshold=threshold)
    latency = measure_inference_latency(model, X_test.iloc[:min(100, len(X_test))], n_iterations=50)

    # Plots
    plot_roc_pr_curves(y_test, probs, model_name="CVR_Test")
    y_pred = (probs >= threshold).astype(int)
    plot_confusion_matrix(y_test, y_pred, model_name="CVR_Test")
    plot_calibration_curves(y_test, {"calibrated": probs}, model_name="CVR_Test")

    results = {
        "metrics": metrics,
        "latency": latency,
        "test_clicked_samples": int(len(test_clicked)),
        "predicted_probs": probs
    }

    logger.info(f"CVR Test ROC-AUC: {metrics['roc_auc']:.4f}, PR-AUC: {metrics['pr_auc']:.4f}, F1: {metrics['f1']:.4f}, Brier: {metrics['brier_score']:.5f}, p95: {latency['p95_ms']:.2f}ms")
    return results
