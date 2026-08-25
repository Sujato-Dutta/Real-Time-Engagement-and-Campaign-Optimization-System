import pandas as pd
from typing import Tuple
from src.engagement.features.behavioral import compute_behavioral_features
from src.engagement.features.aggregates import HistoricalFeatureExtractor
from src.engagement.utils.logging import logger

def build_all_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, HistoricalFeatureExtractor]:
    """Build all behavioral and leakage-safe historical features across train, val, test splits."""
    logger.info("Computing behavioral features on train, val, and test...")
    train_feat = compute_behavioral_features(train_df)
    val_feat = compute_behavioral_features(val_df)
    test_feat = compute_behavioral_features(test_df)

    logger.info("Fitting leakage-safe historical feature extractor on train...")
    extractor = HistoricalFeatureExtractor()
    train_feat = extractor.fit_transform(train_feat)

    logger.info("Transforming validation features using learned historical state...")
    val_feat = extractor.transform(val_feat, update_state=True)

    logger.info("Transforming test features using learned historical state...")
    test_feat = extractor.transform(test_feat, update_state=False)

    logger.info(f"Feature generation complete: Train={train_feat.shape}, Val={val_feat.shape}, Test={test_feat.shape}")
    return train_feat, val_feat, test_feat, extractor
