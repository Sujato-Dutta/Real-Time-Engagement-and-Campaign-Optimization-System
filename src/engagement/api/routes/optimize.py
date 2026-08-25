from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from src.engagement.api.schemas import OptimizationRequest, OptimizationResponse
from src.engagement.api.dependencies import get_optimization_service, get_db
from src.engagement.database.repository import EngagementRepository
from src.engagement.monitoring.prometheus_metrics import OPTIMIZATION_BUDGET_GAUGE, OPTIMIZATION_ROI_GAUGE

router = APIRouter(prefix="/optimize", tags=["Optimization"])

@router.post("/campaign", response_model=OptimizationResponse)
def optimize_campaign(payload: OptimizationRequest, db: Session = Depends(get_db)):
    """Evaluate impression candidates and optimize budget allocation using constrained Expected Value maximization."""
    service = get_optimization_service()
    candidates_list = [c.model_dump() for c in payload.candidates]

    res = service.optimize_campaign(
        candidates=candidates_list,
        budget=payload.budget,
        strategy=payload.strategy
    )

    OPTIMIZATION_BUDGET_GAUGE.labels(strategy=payload.strategy).set(res["total_spent"])
    OPTIMIZATION_ROI_GAUGE.labels(strategy=payload.strategy).set(res["expected_roi"])

    try:
        repo = EngagementRepository(db)
        repo.log_campaign_decision(res)
    except Exception:
        pass

    return OptimizationResponse(
        strategy=res["strategy"],
        budget=res["budget"],
        total_spent=res["total_spent"],
        budget_utilization_pct=res["budget_utilization_pct"],
        impressions_served=res["impressions_served"],
        total_candidates=res["total_candidates"],
        expected_clicks=res["expected_clicks"],
        expected_conversions=res["expected_conversions"],
        total_expected_value=res["total_expected_value"],
        cost_per_expected_conversion=res["cost_per_expected_conversion"],
        expected_roi=res["expected_roi"],
        selected_impressions=res.get("selected_impressions", [])
    )
