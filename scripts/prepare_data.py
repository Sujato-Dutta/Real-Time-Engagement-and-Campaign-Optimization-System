import sys
import joblib
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.engagement.data.ingest import ingest_and_split
from src.engagement.features.build_features import build_all_features
from src.engagement.utils.paths import DATA_DIR, ensure_directories
from src.engagement.utils.logging import logger

def main():
    ensure_directories()
    logger.info("Starting data preparation and feature engineering pipeline...")
    train_df, val_df, test_df = ingest_and_split()

    train_feat, val_feat, test_feat, extractor = build_all_features(train_df, val_df, test_df)

    processed_dir = DATA_DIR / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    train_feat.to_parquet(processed_dir / "train_features.parquet", index=False)
    val_feat.to_parquet(processed_dir / "val_features.parquet", index=False)
    test_feat.to_parquet(processed_dir / "test_features.parquet", index=False)

    # Save extractor
    joblib.dump(extractor, processed_dir / "historical_extractor.joblib")

    logger.info(f"Feature engineering pipeline completed successfully. Artifacts saved to {processed_dir}")

if __name__ == "__main__":
    main()
