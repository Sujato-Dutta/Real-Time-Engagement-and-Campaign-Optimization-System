import pandas as pd
from typing import Dict, Any, List, Optional
from src.engagement.services.engagement_service import EngagementService
from src.engagement.optimization.budget_optimizer import CampaignBudgetOptimizer
from src.engagement.utils.logging import logger

class OptimizationService:
    """End-to-end service for scoring candidate impressions and optimizing budget allocations."""

    def __init__(self, version: str = "production"):
        self.engagement_service = EngagementService(version=version)
        self.optimizer = CampaignBudgetOptimizer()

    def optimize_campaign(
        self,
        candidates: List[Dict[str, Any]],
        budget: float = 250.0,
        strategy: str = "calibrated_expected_value"
    ) -> Dict[str, Any]:
        """Score candidate impressions and allocate budget."""
        if not candidates:
            raise ValueError("Candidate list cannot be empty.")

        # Score candidates if p_ctr or p_cvr not already provided
        scored_candidates = []
        for cand in candidates:
            cand_copy = cand.copy()
            if "p_ctr" not in cand_copy or "p_cvr" not in cand_copy:
                scored = self.engagement_service.score_impression(cand_copy)
                cand_copy["p_ctr"] = scored["predicted_ctr"]
                cand_copy["p_cvr"] = scored["predicted_cvr"]
                cand_copy["expected_value"] = scored["expected_value"]
            scored_candidates.append(cand_copy)

        candidates_df = pd.DataFrame(scored_candidates)
        result = self.optimizer.optimize(candidates_df, total_budget=budget, strategy=strategy)
        return result
