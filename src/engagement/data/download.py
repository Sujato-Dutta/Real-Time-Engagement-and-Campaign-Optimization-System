import pandas as pd
from pathlib import Path
from src.engagement.utils.paths import DATA_DIR
from src.engagement.utils.logging import logger

def get_raw_data_path() -> Path:
    """Returns the primary dataset path."""
    primary_path = DATA_DIR / "engagement_33k_full.csv"
    if not primary_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at {primary_path}")
    return primary_path

def load_raw_dataset() -> pd.DataFrame:
    """Load the complete raw dataset."""
    path = get_raw_data_path()
    logger.info(f"Loading raw dataset from {path}")
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    logger.info(f"Loaded {len(df)} rows and {len(df.columns)} columns")
    return df
