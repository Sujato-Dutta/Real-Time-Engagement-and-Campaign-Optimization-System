import pytest
import pandas as pd
from src.engagement.optimization.budget_optimizer import CampaignBudgetOptimizer
from src.engagement.optimization.expected_value import compute_expected_value

def test_compute_expected_value():
    ev = compute_expected_value(p_ctr=0.2, p_cvr=0.5, conversion_value=50.0)
    assert ev == pytest.approx(5.0)

def test_budget_optimizer_constraints():
    df = pd.DataFrame([
        {"event_id": "1", "campaign_id": "c1", "p_ctr": 0.3, "p_cvr": 0.4, "product_price": 100.0, "conversion_value": 30.0, "impression_cost": 1.0},
        {"event_id": "2", "campaign_id": "c1", "p_ctr": 0.1, "p_cvr": 0.1, "product_price": 50.0, "conversion_value": 15.0, "impression_cost": 1.0},
        {"event_id": "3", "campaign_id": "c2", "p_ctr": 0.5, "p_cvr": 0.5, "product_price": 120.0, "conversion_value": 40.0, "impression_cost": 1.0},
    ])

    optimizer = CampaignBudgetOptimizer()
    res = optimizer.optimize(df, total_budget=2.0, strategy="calibrated_expected_value")

    # Spent must not exceed total budget
    assert res["total_spent"] <= 2.0
    # Must serve exactly 2 impressions (since cost is 1.0 each)
    assert res["impressions_served"] == 2
    # Top EV items should be #3 (EV=10.0) and #1 (EV=3.6)
    selected_ids = [row["event_id"] for row in res["selected_impressions"]]
    assert "3" in selected_ids
    assert "1" in selected_ids
