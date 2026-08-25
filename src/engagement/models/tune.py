import optuna
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import log_loss, roc_auc_score, average_precision_score
from typing import Dict, Any, Tuple
from src.engagement.data.preprocess import get_preprocessor
from src.engagement.utils.logging import logger

optuna.logging.set_verbosity(optuna.logging.WARNING)

def tune_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_trials: int = 25,
    random_state: int = 42
) -> Tuple[Dict[str, Any], Pipeline]:
    """Tune XGBoost hyperparameters with Optuna."""
    preprocessor = get_preprocessor(scale_numerical=False)
    X_train_trans = preprocessor.fit_transform(X_train)
    X_val_trans = preprocessor.transform(X_val)

    # Class weight ratio
    pos_weight = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 80, 200, step=20),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, min(pos_weight, 5.0)),
            "random_state": random_state,
            "eval_metric": "logloss",
            "n_jobs": 1,
        }
        model = XGBClassifier(**params)
        model.fit(X_train_trans, y_train)
        probs = model.predict_proba(X_val_trans)[:, 1]
        loss = log_loss(y_val, probs)
        return loss

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)

    best_params = study.best_params
    best_params["random_state"] = random_state
    best_params["eval_metric"] = "logloss"
    best_params["n_jobs"] = 1

    best_pipeline = Pipeline([
        ("preprocessor", get_preprocessor(scale_numerical=False)),
        ("classifier", XGBClassifier(**best_params))
    ])
    best_pipeline.fit(X_train, y_train)

    logger.info(f"XGBoost Optuna tuning complete. Best Val LogLoss: {study.best_value:.4f}")
    return best_params, best_pipeline

def tune_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_trials: int = 25,
    random_state: int = 42
) -> Tuple[Dict[str, Any], Pipeline]:
    """Tune LightGBM hyperparameters with Optuna."""
    preprocessor = get_preprocessor(scale_numerical=False)
    X_train_trans = preprocessor.fit_transform(X_train)
    X_val_trans = preprocessor.transform(X_val)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 80, 200, step=20),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "random_state": random_state,
            "verbose": -1,
            "n_jobs": 1,
        }
        model = LGBMClassifier(**params)
        model.fit(X_train_trans, y_train)
        probs = model.predict_proba(X_val_trans)[:, 1]
        return log_loss(y_val, probs)

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)

    best_params = study.best_params
    best_params["random_state"] = random_state
    best_params["verbose"] = -1
    best_params["n_jobs"] = 1

    best_pipeline = Pipeline([
        ("preprocessor", get_preprocessor(scale_numerical=False)),
        ("classifier", LGBMClassifier(**best_params))
    ])
    best_pipeline.fit(X_train, y_train)

    logger.info(f"LightGBM Optuna tuning complete. Best Val LogLoss: {study.best_value:.4f}")
    return best_params, best_pipeline
