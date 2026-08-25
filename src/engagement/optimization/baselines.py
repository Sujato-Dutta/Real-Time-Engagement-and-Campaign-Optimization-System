import pandas as pd
from typing import Dict, Any
from src.engagement.optimization.budget_optimizer import CampaignBudgetOptimizer

def run_baseline_comparison(
    candidates_df: pd.DataFrame,
    budget: float = 250.0,
    conversion_value: float = 45.0
) -> Dict[str, Dict[str, Any]]:
    """Compare Random vs CTR-Only vs Calibrated Expected Value allocation strategies."""
    optimizer = CampaignBudgetOptimizer(default_budget=budget, default_conversion_value=conversion_value)

    random_res = optimizer.optimize(candidates_df, total_budget=budget, strategy="random")
    ctr_res = optimizer.optimize(candidates_df, total_budget=budget, strategy="ctr_only")
    ev_res = optimizer.optimize(candidates_df, total_budget=budget, strategy="calibrated_expected_value")

    return {
        "random": random_res,
        "ctr_only": ctr_res,
        "calibrated_expected_value": ev_res
    }
