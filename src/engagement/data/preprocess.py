from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from typing import List, Tuple
from src.engagement.utils.constants import CATEGORICAL_FEATURES, RAW_NUMERICAL_FEATURES, ENGINEERED_NUMERICAL_FEATURES

def get_preprocessor(categorical_cols: List[str] = None, numerical_cols: List[str] = None, scale_numerical: bool = False) -> ColumnTransformer:
    """Build a ColumnTransformer for preprocessing categorical and numerical features."""
    if categorical_cols is None:
        categorical_cols = CATEGORICAL_FEATURES
    if numerical_cols is None:
        numerical_cols = RAW_NUMERICAL_FEATURES + ENGINEERED_NUMERICAL_FEATURES

    # Categorical pipeline: Impute missing with constant and One-Hot Encode (handle unknown)
    cat_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    # Numerical pipeline: Median imputer + optional standard scaler
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numerical:
        num_steps.append(("scaler", StandardScaler()))
    num_transformer = Pipeline(steps=num_steps)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_transformer, numerical_cols),
            ("cat", cat_transformer, categorical_cols),
        ],
        remainder="drop"
    )

    return preprocessor
