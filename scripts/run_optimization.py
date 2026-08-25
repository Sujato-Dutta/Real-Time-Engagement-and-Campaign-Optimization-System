import sys
import pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.engagement.models.serialization import load_model_package
from src.engagement.optimization.evaluate_optimizer import evaluate_and_plot_optimizer
from src.engagement.utils.paths import DATA_DIR, ensure_directories
from src.engagement.utils.constants import ALL_MODEL_FEATURES
from src.engagement.utils.logging import logger

def main():
    ensure_directories()
    test_path = DATA_DIR / "processed" / "test_features.parquet"
    if not test_path.exists():
        logger.error(f"Test features not found at {test_path}")
        return

    test_df = pd.read_parquet(test_path)

    # Score test candidates with CTR and CVR models
    ctr_pkg = load_model_package("ctr", version="production")
    cvr_pkg = load_model_package("cvr", version="production")

    X_test = test_df[ALL_MODEL_FEATURES]
    test_df["p_ctr"] = ctr_pkg["model"].predict_proba(X_test)[:, 1]
    test_df["p_cvr"] = cvr_pkg["model"].predict_proba(X_test)[:, 1]

    # Run optimizer benchmark under a tight budget constraint to demonstrate candidate selectivity
    logger.info("Executing Campaign Budget Optimizer baseline evaluation on test candidate impressions under constrained budget ($25.00)...")
    results = evaluate_and_plot_optimizer(test_df, budget=25.0)
    logger.info(f"Campaign optimizer benchmark finished. Results saved to {results['json_path']}")

if __name__ == "__main__":
    main()
