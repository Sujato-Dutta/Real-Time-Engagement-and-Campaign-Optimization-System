import pandas as pd
import numpy as np
from typing import Dict, Any
from src.engagement.models.baselines import get_baseline_models
from src.engagement.models.tune import tune_xgboost, tune_lightgbm
from src.engagement.models.calibrate import compare_calibrations, evaluate_calibration
from src.engagement.models.threshold import find_optimal_threshold
from src.engagement.models.serialization import save_model_package
from src.engagement.utils.constants import CTR_TARGET, CVR_TARGET, ALL_MODEL_FEATURES
from src.engagement.utils.logging import logger
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, log_loss

def train_and_compare_cvr_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_extractor: Any = None,
    optuna_trials: int = 25,
    version: str = "production"
) -> Dict[str, Any]:
    """Train baseline and tree-based CVR models on clicked impressions (clicked == 1), calibrate, and save."""
    # Filter strictly to clicked events
    train_clicked = train_df[train_df[CTR_TARGET] == 1].copy().reset_index(drop=True)
    val_clicked = val_df[val_df[CTR_TARGET] == 1].copy().reset_index(drop=True)

    X_train = train_clicked[ALL_MODEL_FEATURES]
    y_train = train_clicked[CVR_TARGET]
    X_val = val_clicked[ALL_MODEL_FEATURES]
    y_val = val_clicked[CVR_TARGET]

    logger.info(f"Training CVR models on {len(X_train)} clicked samples, validating on {len(X_val)} clicked samples...")

    models_dict = get_baseline_models()
    trained_models = {}
    val_performances = {}

    # 1. Fit baselines
    for name, pipeline in models_dict.items():
        logger.info(f"Fitting CVR baseline: {name}...")
        pipeline.fit(X_train, y_train)
        probs = pipeline.predict_proba(X_val)[:, 1]
        trained_models[name] = pipeline
        val_performances[name] = {
            "roc_auc": float(roc_auc_score(y_val, probs)),
            "pr_auc": float(average_precision_score(y_val, probs)),
            "log_loss": float(log_loss(y_val, np.clip(probs, 1e-7, 1 - 1e-7))),
        }
        logger.info(f"CVR {name} - ROC-AUC: {val_performances[name]['roc_auc']:.4f}, PR-AUC: {val_performances[name]['pr_auc']:.4f}")

    # 2. Tune and fit XGBoost (Primary)
    logger.info("Tuning XGBoost for CVR with Optuna...")
    xgb_params, xgb_pipeline = tune_xgboost(X_train, y_train, X_val, y_val, n_trials=optuna_trials)
    xgb_probs = xgb_pipeline.predict_proba(X_val)[:, 1]
    trained_models["xgboost"] = xgb_pipeline
    val_performances["xgboost"] = {
        "roc_auc": float(roc_auc_score(y_val, xgb_probs)),
        "pr_auc": float(average_precision_score(y_val, xgb_probs)),
        "log_loss": float(log_loss(y_val, np.clip(xgb_probs, 1e-7, 1 - 1e-7))),
        "best_params": xgb_params
    }
    logger.info(f"CVR XGBoost - ROC-AUC: {val_performances['xgboost']['roc_auc']:.4f}, PR-AUC: {val_performances['xgboost']['pr_auc']:.4f}")

    # 3. Tune and fit LightGBM
    logger.info("Tuning LightGBM for CVR with Optuna...")
    lgb_params, lgb_pipeline = tune_lightgbm(X_train, y_train, X_val, y_val, n_trials=optuna_trials)
    lgb_probs = lgb_pipeline.predict_proba(X_val)[:, 1]
    trained_models["lightgbm"] = lgb_pipeline
    val_performances["lightgbm"] = {
        "roc_auc": float(roc_auc_score(y_val, lgb_probs)),
        "pr_auc": float(average_precision_score(y_val, lgb_probs)),
        "log_loss": float(log_loss(y_val, np.clip(lgb_probs, 1e-7, 1 - 1e-7))),
        "best_params": lgb_params
    }
    logger.info(f"CVR LightGBM - ROC-AUC: {val_performances['lightgbm']['roc_auc']:.4f}, PR-AUC: {val_performances['lightgbm']['pr_auc']:.4f}")

    # 4. Select best candidate
    best_name = "xgboost"
    best_candidate = trained_models[best_name]

    # 5. Probability Calibration on validation set
    logger.info(f"Calibrating best CVR model ({best_name})...")
    calib_results = compare_calibrations(best_candidate, X_val, y_val)
    best_calib_model = calib_results["best_model"]
    best_calib_method = calib_results["best_method"]
    final_probs = calib_results[best_calib_method]["probs"]

    # 6. Optimal decision threshold
    opt_threshold, opt_f1 = find_optimal_threshold(y_val.values, final_probs)
    logger.info(f"Optimal CVR decision threshold: {opt_threshold:.4f} (Val F1: {opt_f1:.4f})")

    # 7. Package and save
    metadata = {
        "target": "converted",
        "best_base_model": best_name,
        "calibration_method": best_calib_method,
        "optimal_threshold": opt_threshold,
        "val_f1": opt_f1,
        "val_metrics": {
            "roc_auc": float(roc_auc_score(y_val, final_probs)),
            "pr_auc": float(average_precision_score(y_val, final_probs)),
            **calib_results[best_calib_method]["metrics"]
        },
        "all_model_performances": val_performances,
        "calibration_comparison": {k: v["metrics"] for k, v in calib_results.items() if k in ["uncalibrated", "sigmoid", "isotonic"]},
        "features": ALL_MODEL_FEATURES
    }

    save_path = save_model_package(
        model=best_calib_model,
        model_name="cvr",
        version=version,
        metadata=metadata,
        feature_extractor=feature_extractor,
        threshold=opt_threshold,
        calibration_method=best_calib_method
    )

    return {
        "best_model": best_calib_model,
        "model_name": "cvr",
        "version": version,
        "metadata": metadata,
        "save_path": str(save_path),
        "trained_models": trained_models,
        "val_performances": val_performances,
        "calib_results": calib_results
    }
