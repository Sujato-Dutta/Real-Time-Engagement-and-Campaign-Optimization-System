import pandas as pd
import numpy as np
import time
from typing import Dict, Any, List, Optional
from src.engagement.models.serialization import load_model_package
from src.engagement.features.behavioral import compute_behavioral_features
from src.engagement.evaluation.explain import ModelExplainer
from src.engagement.utils.constants import CATEGORICAL_FEATURES, ALL_MODEL_FEATURES
from src.engagement.utils.logging import logger

class CVRService:
    """Service handling real-time post-click CVR probability inference."""

    def __init__(self, version: str = "production"):
        self.version = version
        self.package = load_model_package("cvr", version=version)
        self.model = self.package["model"]
        self.extractor = self.package.get("feature_extractor")
        self.threshold = self.package.get("threshold", 0.5)
        self.metadata = self.package.get("metadata", {})
        self.explainer: Optional[ModelExplainer] = None

    def _prepare_features(self, data: Dict[str, Any]) -> pd.DataFrame:
        """Convert input request dictionary into full model feature dataframe."""
        df = pd.DataFrame([data])
        df = compute_behavioral_features(df)
        if self.extractor is not None:
            df = self.extractor.transform(df, update_state=False)
        for feat in ALL_MODEL_FEATURES:
            if feat not in df.columns:
                if feat in CATEGORICAL_FEATURES:
                    df[feat] = "missing"
                else:
                    df[feat] = 0.0
        return df[ALL_MODEL_FEATURES]

    def predict(self, data: Dict[str, Any], include_explanation: bool = False) -> Dict[str, Any]:
        """Predict post-click conversion probability."""
        t0 = time.perf_counter()
        features_df = self._prepare_features(data)
        prob = float(self.model.predict_proba(features_df)[0, 1])
        t1 = time.perf_counter()
        latency_ms = (t1 - t0) * 1000.0

        decision = bool(prob >= self.threshold)

        explanation = None
        if include_explanation:
            if self.explainer is None:
                self.explainer = ModelExplainer(self.model, features_df)
            explanation = self.explainer.explain_instance(features_df, top_k=6)

        return {
            "predicted_cvr": prob,
            "decision": decision,
            "threshold": self.threshold,
            "model_version": self.version,
            "latency_ms": latency_ms,
            "explanation": explanation
        }

    def predict_batch(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Predict CVR for a batch of impressions."""
        results = []
        for item in items:
            results.append(self.predict(item))
        return results
