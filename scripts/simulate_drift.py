import sys
import json
import pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.engagement.monitoring.drift import calculate_feature_drift
from src.engagement.models.serialization import load_model_package
from src.engagement.utils.paths import DATA_DIR, REPORTS_DIR, ensure_directories
from src.engagement.utils.constants import ALL_MODEL_FEATURES
from src.engagement.utils.logging import logger

def main():
    ensure_directories()
    train_path = DATA_DIR / "processed" / "train_features.parquet"
    test_path = DATA_DIR / "processed" / "test_features.parquet"

    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)

    # Score predictions for prediction drift
    ctr_pkg = load_model_package("ctr", version="production")
    cvr_pkg = load_model_package("cvr", version="production")

    train_df["predicted_ctr"] = ctr_pkg["model"].predict_proba(train_df[ALL_MODEL_FEATURES])[:, 1]
    test_df["predicted_ctr"] = ctr_pkg["model"].predict_proba(test_df[ALL_MODEL_FEATURES])[:, 1]

    train_df["predicted_cvr"] = cvr_pkg["model"].predict_proba(train_df[ALL_MODEL_FEATURES])[:, 1]
    test_df["predicted_cvr"] = cvr_pkg["model"].predict_proba(test_df[ALL_MODEL_FEATURES])[:, 1]

    monitored = [
        "product_price",
        "session_depth",
        "time_on_site_sec",
        "ad_position",
        "bid_cpc",
        "landing_page_load_ms",
        "predicted_ctr",
        "predicted_cvr"
    ]

    logger.info("Computing Population Stability Index (PSI) and KS-test across train baseline vs test period...")
    drift_results = calculate_feature_drift(train_df, test_df, monitored)

    reports_dir = REPORTS_DIR / "monitoring"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_file = reports_dir / "drift_report.json"

    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(drift_results, f, indent=2)

    logger.info(f"Drift simulation finished. Status: {drift_results['overall_status']}, Drifted features: {drift_results['drifted_features']}")
    logger.info(f"Saved drift report to {report_file}")

if __name__ == "__main__":
    main()
