import sys
import joblib
import pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.engagement.monitoring.retraining import run_challenger_retrain_pipeline
from src.engagement.utils.paths import DATA_DIR, ensure_directories
from src.engagement.utils.logging import logger

def main():
    ensure_directories()
    processed_dir = DATA_DIR / "processed"
    train_path = processed_dir / "train_features.parquet"
    val_path = processed_dir / "val_features.parquet"
    extractor_path = processed_dir / "historical_extractor.joblib"

    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)
    extractor = joblib.load(extractor_path) if extractor_path.exists() else None

    logger.info("Executing automated challenger retraining workflow...")
    ctr_retrain = run_challenger_retrain_pipeline(train_df, val_df, extractor, model_type="ctr")
    cvr_retrain = run_challenger_retrain_pipeline(train_df, val_df, extractor, model_type="cvr")

    logger.info(f"CTR Challenger Status: {ctr_retrain['status']}")
    logger.info(f"CVR Challenger Status: {cvr_retrain['status']}")

if __name__ == "__main__":
    main()
