import numpy as np
import pandas as pd
from typing import Union

def compute_expected_value(
    p_ctr: Union[float, np.ndarray, pd.Series],
    p_cvr: Union[float, np.ndarray, pd.Series],
    conversion_value: Union[float, np.ndarray, pd.Series] = 45.0
) -> Union[float, np.ndarray]:
    """
    Calculates expected campaign value:
    Expected Value = P(click) * P(conversion | click) * conversion_value
    """
    return np.asarray(p_ctr) * np.asarray(p_cvr) * np.asarray(conversion_value)

def compute_expected_ecpc(
    bid_cpc: Union[float, np.ndarray, pd.Series],
    p_ctr: Union[float, np.ndarray, pd.Series],
    impression_cost: Union[float, np.ndarray, pd.Series] = 0.05
) -> Union[float, np.ndarray]:
    """Compute expected cost per impression/bid."""
    # Expected impression cost given serving cost and bid
    return np.maximum(0.01, np.asarray(impression_cost))
