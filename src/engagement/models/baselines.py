import os
os.environ["LOKY_MAX_CPU_COUNT"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from typing import Dict, Any
from src.engagement.data.preprocess import get_preprocessor
import joblib

def get_baseline_models(random_state: int = 42) -> Dict[str, Pipeline]:
    """Returns baseline model pipelines with preprocessing."""
    prep_scaled = get_preprocessor(scale_numerical=True)
    prep_unscaled = get_preprocessor(scale_numerical=False)

    models = {
        "logistic_regression": Pipeline([
            ("preprocessor", prep_scaled),
            ("classifier", LogisticRegression(max_iter=1000, random_state=random_state, class_weight="balanced"))
        ]),
        "random_forest": Pipeline([
            ("preprocessor", prep_unscaled),
            ("classifier", RandomForestClassifier(n_estimators=80, max_depth=7, min_samples_split=10, random_state=random_state, n_jobs=1))
        ]),
        "hist_gradient_boosting": Pipeline([
            ("preprocessor", prep_unscaled),
            ("classifier", GradientBoostingClassifier(n_estimators=80, max_depth=5, learning_rate=0.08, random_state=random_state))
        ]),
    }
    return models
