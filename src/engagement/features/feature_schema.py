from typing import List, Dict
from src.engagement.utils.constants import CATEGORICAL_FEATURES, RAW_NUMERICAL_FEATURES, ENGINEERED_NUMERICAL_FEATURES

def get_feature_schema() -> Dict[str, List[str]]:
    """Returns feature groupings dictionary."""
    return {
        "categorical": CATEGORICAL_FEATURES,
        "raw_numerical": RAW_NUMERICAL_FEATURES,
        "engineered_numerical": ENGINEERED_NUMERICAL_FEATURES,
        "all_model_features": CATEGORICAL_FEATURES + RAW_NUMERICAL_FEATURES + ENGINEERED_NUMERICAL_FEATURES,
    }
