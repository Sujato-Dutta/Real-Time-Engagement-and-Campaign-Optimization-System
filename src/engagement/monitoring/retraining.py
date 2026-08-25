import pandas as pd
from typing import Dict, Any, Tuple
from src.engagement.tracking.model_registry import ModelRegistry
from src.engagement.models.train_ctr import train_and_compare_ctr_models
from src.engagement.models.train_cvr import train_and_compare_cvr_models
from src.engagement.evaluation.metrics import compute_all_metrics
from src.engagement.utils.constants import ALL_MODEL_FEATURES, CTR_TARGET, CVR_TARGET
from src.engagement.utils.logging import logger

def evaluate_challenger_promotion_criteria(
    production_metrics: Dict[str, float],
    challenger_metrics: Dict[str, float],
    min_roc_auc_delta: float = 0.0,
    max_logloss_increase: float = 0.01
) -> Tuple[bool, Dict[str, Any]]:
    """
    Evaluate whether challenger model qualifies to replace the production model.
    Criteria:
      1. Challenger ROC-AUC >= Production ROC-AUC + min_roc_auc_delta
      2. Challenger LogLoss <= Production LogLoss + max_logloss_increase
      3. Challenger Brier Score <= Production Brier Score + 0.01
    """
    prod_auc = production_metrics.get("roc_auc", 0.0)
    chal_auc = challenger_metrics.get("roc_auc", 0.0)

    prod_loss = production_metrics.get("log_loss", 1.0)
    chal_loss = challenger_metrics.get("log_loss", 1.0)

    prod_brier = production_metrics.get("brier_score", 1.0)
    chal_brier = challenger_metrics.get("brier_score", 1.0)

    auc_passed = chal_auc >= (prod_auc + min_roc_auc_delta)
    loss_passed = chal_loss <= (prod_loss + max_logloss_increase)
    brier_passed = chal_brier <= (prod_brier + 0.01)

    all_passed = bool(auc_passed and loss_passed and brier_passed)

    report = {
        "promoted": all_passed,
        "checks": {
            "roc_auc_check": {"passed": bool(auc_passed), "production": prod_auc, "challenger": chal_auc},
            "log_loss_check": {"passed": bool(loss_passed), "production": prod_loss, "challenger": chal_loss},
            "brier_score_check": {"passed": bool(brier_passed), "production": prod_brier, "challenger": chal_brier},
        }
    }

    if all_passed:
        logger.info(f"Challenger passed all acceptance criteria! (Challenger AUC: {chal_auc:.4f} vs Prod: {prod_auc:.4f})")
    else:
        logger.warning(f"Challenger failed acceptance criteria: {report['checks']}")

    return all_passed, report

def run_challenger_retrain_pipeline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_extractor: Any,
    model_type: str = "ctr"
) -> Dict[str, Any]:
    """Train challenger model, evaluate against production, and promote if criteria met."""
    logger.info(f"Starting challenger retraining for {model_type}...")

    if model_type == "ctr":
        chal_res = train_and_compare_ctr_models(train_df, val_df, feature_extractor=feature_extractor, version="challenger")
    else:
        chal_res = train_and_compare_cvr_models(train_df, val_df, feature_extractor=feature_extractor, version="challenger")

    # Load current production model
    try:
        prod_pkg = ModelRegistry.get_production_model(model_type)
        prod_metrics = prod_pkg["metadata"].get("val_metrics", {})
    except Exception:
        logger.warning(f"No existing production model found for {model_type}. Promoting challenger directly.")
        ModelRegistry.promote_challenger_to_production(model_type)
        return {"status": "promoted_initial", "challenger": chal_res}

    chal_metrics = chal_res["metadata"].get("val_metrics", {})
    should_promote, criteria_report = evaluate_challenger_promotion_criteria(prod_metrics, chal_metrics)

    if should_promote:
        ModelRegistry.promote_challenger_to_production(model_type)
        status = "promoted"
    else:
        status = "rejected"

    return {
        "status": status,
        "model_type": model_type,
        "criteria_report": criteria_report,
        "challenger_metrics": chal_metrics,
        "production_metrics": prod_metrics
    }
