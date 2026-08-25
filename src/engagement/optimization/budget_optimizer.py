import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
from src.engagement.optimization.expected_value import compute_expected_value
from src.engagement.utils.logging import logger

class CampaignBudgetOptimizer:
    """Constrained Campaign Budget Optimizer maximizing expected value under budget constraints."""

    def __init__(
        self,
        default_budget: float = 250.0,
        default_conversion_value: float = 45.0,
        min_spend_per_campaign: float = 0.0,
        max_spend_per_campaign: Optional[float] = None
    ):
        self.default_budget = default_budget
        self.default_conversion_value = default_conversion_value
        self.min_spend_per_campaign = min_spend_per_campaign
        self.max_spend_per_campaign = max_spend_per_campaign

    def optimize(
        self,
        candidates_df: pd.DataFrame,
        total_budget: Optional[float] = None,
        strategy: str = "calibrated_expected_value"
    ) -> Dict[str, Any]:
        """
        Allocate budget to candidate impressions using specified strategy.
        Strategies:
          - 'random': random candidate selection until budget exhausted
          - 'ctr_only': greedy ranking by p_ctr / cost
          - 'calibrated_expected_value': greedy ranking by Expected Value / Cost (Knapsack density)
        """
        budget = total_budget if total_budget is not None else self.default_budget
        df = candidates_df.copy().reset_index(drop=True)

        # Ensure required columns
        if "p_ctr" not in df.columns or "p_cvr" not in df.columns:
            raise ValueError("Candidates must contain 'p_ctr' and 'p_cvr' probability columns.")

        if "impression_cost" not in df.columns:
            df["impression_cost"] = 0.05

        if "conversion_value" not in df.columns:
            if "product_price" in df.columns:
                df["conversion_value"] = df["product_price"] * 0.3  # estimated gross profit margin
            else:
                df["conversion_value"] = self.default_conversion_value

        # Calculate Expected Value
        df["expected_value"] = compute_expected_value(df["p_ctr"], df["p_cvr"], df["conversion_value"])

        # Cost per impression
        df["cost"] = np.maximum(0.01, df["impression_cost"])

        # Strategy Ranking Metric
        if strategy == "random":
            df["score"] = np.random.RandomState(42).permutation(len(df))
            sorted_df = df.sort_values("score", ascending=False)
        elif strategy == "ctr_only":
            df["score"] = df["p_ctr"] / df["cost"]
            sorted_df = df.sort_values("score", ascending=False)
        elif strategy == "calibrated_expected_value":
            df["score"] = df["expected_value"] / df["cost"]
            sorted_df = df.sort_values("score", ascending=False)
        else:
            raise ValueError(f"Unknown optimization strategy: {strategy}")

        # Greedy knapsack allocation
        selected_indices = []
        spent = 0.0
        campaign_spend = {}

        for idx, row in sorted_df.iterrows():
            cost = row["cost"]
            cid = str(row.get("campaign_id", "default"))

            # Check campaign max spend constraint
            if self.max_spend_per_campaign is not None:
                if campaign_spend.get(cid, 0.0) + cost > self.max_spend_per_campaign:
                    continue

            if spent + cost <= budget:
                selected_indices.append(idx)
                spent += cost
                campaign_spend[cid] = campaign_spend.get(cid, 0.0) + cost

        selected_df = sorted_df.loc[selected_indices].copy()

        # Outcomes
        expected_conversions = float((selected_df["p_ctr"] * selected_df["p_cvr"]).sum())
        total_expected_value = float(selected_df["expected_value"].sum())
        expected_clicks = float(selected_df["p_ctr"].sum())
        cost_per_expected_conversion = float(spent / max(1e-5, expected_conversions)) if expected_conversions > 0 else 0.0
        roi = float((total_expected_value - spent) / max(1e-5, spent)) if spent > 0 else 0.0

        # Realized metrics if actual labels exist in candidate dataframe
        realized_clicks = int(selected_df["clicked"].sum()) if "clicked" in selected_df.columns else None
        realized_conversions = int(selected_df["converted"].sum()) if "converted" in selected_df.columns else None
        realized_value = float(selected_df["order_value"].sum()) if "order_value" in selected_df.columns else None
        realized_cost_per_conversion = float(spent / max(1, realized_conversions)) if realized_conversions and realized_conversions > 0 else None

        return {
            "strategy": strategy,
            "budget": float(budget),
            "total_spent": float(spent),
            "budget_utilization_pct": float((spent / budget) * 100.0) if budget > 0 else 0.0,
            "impressions_served": int(len(selected_df)),
            "total_candidates": int(len(df)),
            "expected_clicks": expected_clicks,
            "expected_conversions": expected_conversions,
            "total_expected_value": total_expected_value,
            "cost_per_expected_conversion": cost_per_expected_conversion,
            "expected_roi": roi,
            "realized_clicks": realized_clicks,
            "realized_conversions": realized_conversions,
            "realized_value": realized_value,
            "realized_cost_per_conversion": realized_cost_per_conversion,
            "selected_impressions": selected_df[[col for col in ["event_id", "user_id", "campaign_id", "ad_id", "p_ctr", "p_cvr", "expected_value", "cost"] if col in selected_df.columns]].head(50).to_dict(orient="records")
        }
