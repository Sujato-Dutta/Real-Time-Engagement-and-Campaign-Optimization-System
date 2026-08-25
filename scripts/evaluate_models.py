import sys
import json
import pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.engagement.models.serialization import load_model_package
from src.engagement.evaluation.evaluate_ctr import evaluate_ctr_test
from src.engagement.evaluation.evaluate_cvr import evaluate_cvr_test
from src.engagement.evaluation.explain import ModelExplainer
from src.engagement.tracking.experiments import track_training_experiment
from src.engagement.utils.paths import DATA_DIR, REPORTS_DIR, FIGURES_DIR, METRICS_DIR, ensure_directories
from src.engagement.utils.constants import ALL_MODEL_FEATURES
from src.engagement.utils.logging import logger

def main():
    ensure_directories()
    test_path = DATA_DIR / "processed" / "test_features.parquet"
    if not test_path.exists():
        logger.error(f"Test features not found at {test_path}")
        return

    test_df = pd.read_parquet(test_path)

    # 1. Evaluate CTR
    logger.info("Loading CTR production model for final test evaluation...")
    ctr_pkg = load_model_package("ctr", version="production")
    ctr_results = evaluate_ctr_test(ctr_pkg, test_df)

    # 2. Evaluate CVR
    logger.info("Loading CVR production model for final test evaluation...")
    cvr_pkg = load_model_package("cvr", version="production")
    cvr_results = evaluate_cvr_test(cvr_pkg, test_df)

    # 3. Compute SHAP explanations on background sample
    logger.info("Computing SHAP feature importances on test sample...")
    sample_df = test_df[ALL_MODEL_FEATURES].sample(min(300, len(test_df)), random_state=42)
    explainer = ModelExplainer(ctr_pkg["model"], sample_df)
    shap_results = explainer.explain_global(sample_df, max_display=15, save_path=FIGURES_DIR / "shap_summary_ctr.png")

    # 4. Save metrics report
    metrics_summary = {
        "ctr_test_metrics": ctr_results["metrics"],
        "ctr_latency": ctr_results["latency"],
        "cvr_test_metrics": cvr_results["metrics"],
        "cvr_latency": cvr_results["latency"],
        "top_shap_features": shap_results["feature_importance"][:10]
    }

    metrics_file = METRICS_DIR / "test_evaluation_summary.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)
    logger.info(f"Saved evaluation metrics summary to {metrics_file}")

    # 5. Log to MLflow
    try:
        track_training_experiment(
            model_name="ctr_production",
            version="production",
            params=ctr_pkg["metadata"].get("all_model_performances", {}).get("xgboost", {}).get("best_params", {}),
            val_metrics=ctr_pkg["metadata"].get("val_metrics", {}),
            test_metrics=ctr_results["metrics"],
            artifacts={
                "shap_plot": str(FIGURES_DIR / "shap_summary_ctr.png"),
                "metrics_json": str(metrics_file)
            }
        )
    except Exception as e:
        logger.warning(f"MLflow logging notice: {e}")

    logger.info("Test set evaluation completed successfully!")

if __name__ == "__main__":
    main()
