import pandas as pd
from typing import Tuple, Dict
from src.engagement.data.download import load_raw_dataset
from src.engagement.data.validate import validate_dataset
from src.engagement.utils.logging import logger
from src.engagement.utils.constants import SPLIT_COL

def ingest_and_split() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Ingest raw dataset, validate it, and return train, validation, test splits."""
    df = load_raw_dataset()
    val_report = validate_dataset(df)
    if not val_report["is_valid"]:
        raise ValueError(f"Dataset failed validation: {val_report['errors']}")

    if SPLIT_COL not in df.columns:
        raise ValueError(f"Split column '{SPLIT_COL}' not present in dataset.")

    train_df = df[df[SPLIT_COL] == "train"].copy().reset_index(drop=True)
    val_df = df[df[SPLIT_COL] == "validation"].copy().reset_index(drop=True)
    test_df = df[df[SPLIT_COL] == "test"].copy().reset_index(drop=True)

    logger.info(f"Ingestion complete: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    return train_df, val_df, test_df
