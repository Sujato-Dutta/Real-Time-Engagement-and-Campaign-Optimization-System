import pandas as pd
from typing import Dict, Any, List
from src.engagement.utils.logging import logger
from src.engagement.utils.constants import CTR_TARGET, CVR_TARGET, REVENUE_COL

def validate_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Validate dataset structure, target consistency, and data ranges."""
    report = {
        "is_valid": True,
        "errors": [],
        "warnings": [],
        "metrics": {}
    }

    # 1. Row count check
    if len(df) == 0:
        report["is_valid"] = False
        report["errors"].append("Dataset is empty.")
        return report

    # 2. Target presence
    for col in [CTR_TARGET, CVR_TARGET]:
        if col not in df.columns:
            report["is_valid"] = False
            report["errors"].append(f"Required target column '{col}' missing.")

    # 3. Logical consistency: converted=1 only when clicked=1
    if CTR_TARGET in df.columns and CVR_TARGET in df.columns:
        invalid_conversions = df[(df[CTR_TARGET] == 0) & (df[CVR_TARGET] == 1)]
        if len(invalid_conversions) > 0:
            report["is_valid"] = False
            report["errors"].append(f"Found {len(invalid_conversions)} invalid rows where converted=1 but clicked=0.")

    # 4. Check missing values
    missing = df.isnull().sum()
    missing_dict = missing[missing > 0].to_dict()
    report["metrics"]["missing_values"] = missing_dict

    # 5. Summary metrics
    report["metrics"]["total_rows"] = int(len(df))
    if CTR_TARGET in df.columns:
        report["metrics"]["ctr"] = float(df[CTR_TARGET].mean())
    if CVR_TARGET in df.columns and (df[CTR_TARGET] == 1).sum() > 0:
        report["metrics"]["post_click_cvr"] = float(df[df[CTR_TARGET] == 1][CVR_TARGET].mean())

    if report["is_valid"]:
        logger.info(f"Dataset validation passed. Rows: {len(df)}, CTR: {report['metrics'].get('ctr', 0):.4f}")
    else:
        logger.error(f"Dataset validation failed: {report['errors']}")

    return report
