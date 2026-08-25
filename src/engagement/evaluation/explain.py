import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Any, List, Optional
from src.engagement.utils.paths import FIGURES_DIR
from src.engagement.utils.logging import logger

class ModelExplainer:
    """SHAP Explainer for global and local tree feature contributions."""

    def __init__(self, model_pipeline: Any, background_sample: pd.DataFrame):
        # Extract preprocessor and tree estimator
        if hasattr(model_pipeline, "base_pipeline"):
            inner = model_pipeline.base_pipeline
        elif hasattr(model_pipeline, "estimator"):  # CalibratedClassifierCV wrapper
            inner = model_pipeline.estimator
        elif hasattr(model_pipeline, "calibrated_classifiers_"):
            inner = model_pipeline.calibrated_classifiers_[0].estimator
        else:
            inner = model_pipeline

        if hasattr(inner, "named_steps"):
            self.preprocessor = inner.named_steps.get("preprocessor")
            self.classifier = inner.named_steps.get("classifier")
        else:
            self.preprocessor = None
            self.classifier = inner

        self.background_sample = background_sample
        if self.preprocessor is not None:
            self.bg_transformed = self.preprocessor.transform(background_sample)
            # Try to get feature names
            try:
                self.feature_names = list(self.preprocessor.get_feature_names_out())
            except Exception:
                self.feature_names = [f"feat_{i}" for i in range(self.bg_transformed.shape[1])]
        else:
            self.bg_transformed = background_sample.values
            self.feature_names = list(background_sample.columns)

        try:
            self.explainer = shap.TreeExplainer(self.classifier)
        except Exception:
            # Fallback to KernelExplainer if not tree model
            self.explainer = shap.Explainer(self.classifier, self.bg_transformed)

    def explain_global(self, X_eval: pd.DataFrame, max_display: int = 15, save_path: Optional[Path] = None) -> Dict[str, Any]:
        """Compute global SHAP values and save summary plot."""
        if self.preprocessor is not None:
            X_trans = self.preprocessor.transform(X_eval)
        else:
            X_trans = X_eval.values

        shap_values = self.explainer.shap_values(X_trans)
        if isinstance(shap_values, list) and len(shap_values) == 2:
            shap_values = shap_values[1]  # positive class

        mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
        feature_importance = sorted(
            [{"feature": name, "importance": float(score)} for name, score in zip(self.feature_names, mean_abs_shap)],
            key=lambda x: x["importance"],
            reverse=True
        )

        # Plot summary bar
        fig, ax = plt.subplots(figsize=(10, 6))
        top_features = feature_importance[:max_display]
        y_pos = np.arange(len(top_features))
        ax.barh(y_pos, [f["importance"] for f in reversed(top_features)], color="#3498db")
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f["feature"].replace("num__", "").replace("cat__", "") for f in reversed(top_features)])
        ax.set_xlabel("Mean |SHAP Value| (Impact on Model Output)")
        ax.set_title(f"Top {max_display} Global Feature Importances (SHAP)")
        ax.grid(True, alpha=0.3)

        if save_path is None:
            save_path = FIGURES_DIR / "shap_feature_importance.png"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved SHAP summary plot to {save_path}")

        return {
            "feature_importance": feature_importance,
            "plot_path": str(save_path)
        }

    def explain_instance(self, single_row_df: pd.DataFrame, top_k: int = 8) -> List[Dict[str, Any]]:
        """Compute local SHAP contributions for an individual prediction."""
        if self.preprocessor is not None:
            X_trans = self.preprocessor.transform(single_row_df)
        else:
            X_trans = single_row_df.values

        shap_vals = self.explainer.shap_values(X_trans)
        if isinstance(shap_vals, list) and len(shap_vals) == 2:
            shap_vals = shap_vals[1]

        row_shap = shap_vals[0] if len(shap_vals.shape) > 1 else shap_vals
        contributions = []
        for name, val in zip(self.feature_names, row_shap):
            clean_name = name.replace("num__", "").replace("cat__", "")
            contributions.append({
                "feature": clean_name,
                "shap_value": float(val),
                "direction": "positive" if val >= 0 else "negative"
            })

        contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
        return contributions[:top_k]
