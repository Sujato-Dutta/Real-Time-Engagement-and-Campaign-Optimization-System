import sys
import joblib
import pandas as pd
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.engagement.models.train_cvr import train_and_compare_cvr_models
from src.engagement.utils.paths import DATA_DIR, ensure_directories
from src.engagement.utils.logging import logger

def main():
    ensure_directories()
    processed_dir = DATA_DIR / "processed"
    train_path = processed_dir / "train_features.parquet"
    val_path = processed_dir / "val_features.parquet"
    extractor_path = processed_dir / "historical_extractor.joblib"

    if not train_path.exists() or not val_path.exists():
        logger.info("Processed features not found. Running prepare_data first...")
        from scripts.prepare_data import main as prep_main
        prep_main()

    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)
    extractor = joblib.load(extractor_path) if extractor_path.exists() else None

    logger.info("Initiating CVR model training and calibration suite on clicked impressions...")
    results = train_and_compare_cvr_models(
        train_df=train_df,
        val_df=val_df,
        feature_extractor=extractor,
        optuna_trials=20,
        version="production"
    )

    logger.info(f"CVR Model training successfully completed. Saved package: {results['save_path']}")

if __name__ == "__main__":
    main()
