import pandas as pd
from typing import Tuple

def extract_split(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    """Extract a chronological split by name."""
    split_df = df[df["split"] == split_name].copy()
    split_df["timestamp"] = pd.to_datetime(split_df["timestamp"])
    return split_df.sort_values("timestamp").reset_index(drop=True)
