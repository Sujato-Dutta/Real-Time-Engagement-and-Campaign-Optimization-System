from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from src.engagement.api.schemas import ImpressionInput, EngagementPredictionResponse
from src.engagement.api.dependencies import get_engagement_service, get_db
from src.engagement.database.repository import EngagementRepository
from src.engagement.monitoring.prometheus_metrics import PREDICTION_CTR_HIST, PREDICTION_CVR_HIST

router = APIRouter(prefix="/predict", tags=["Prediction"])

@router.post("/engagement", response_model=EngagementPredictionResponse)
def predict_engagement(
    payload: ImpressionInput,
    explain: bool = Query(default=False, description="Include SHAP explanation for prediction"),
    db: Session = Depends(get_db)
):
    """Predict joint CTR, CVR, and Expected Monetary Value for an impression candidate."""
    service = get_engagement_service()
    res = service.score_impression(payload.model_dump(), include_explanation=explain)

    PREDICTION_CTR_HIST.observe(res["predicted_ctr"])
    PREDICTION_CVR_HIST.observe(res["predicted_cvr"])

    try:
        repo = EngagementRepository(db)
        repo.log_prediction(
            event_id=payload.event_id or "event_unassigned",
            user_id=payload.user_id or "anon",
            campaign_id=payload.campaign_id or "none",
            ad_id=payload.ad_id or "none",
            predicted_ctr=res["predicted_ctr"],
            predicted_cvr=res["predicted_cvr"],
            expected_value=res["expected_value"],
            model_version=res["model_version"],
            latency_ms=res["total_latency_ms"],
            features=payload.model_dump()
        )
    except Exception:
        pass

    return EngagementPredictionResponse(
        event_id=payload.event_id,
        predicted_ctr=res["predicted_ctr"],
        predicted_cvr=res["predicted_cvr"],
        joint_p_conversion=res["joint_p_conversion"],
        conversion_value=res["conversion_value"],
        expected_value=res["expected_value"],
        ctr_decision=res["ctr_decision"],
        cvr_decision=res["cvr_decision"],
        model_version=res["model_version"],
        total_latency_ms=res["total_latency_ms"],
        ctr_explanation=res.get("ctr_explanation"),
        cvr_explanation=res.get("cvr_explanation")
    )
