from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from src.engagement.api.schemas import ImpressionInput, CVRPredictionResponse
from src.engagement.api.dependencies import get_engagement_service, get_db
from src.engagement.database.repository import EngagementRepository
from src.engagement.monitoring.prometheus_metrics import PREDICTION_CVR_HIST

router = APIRouter(prefix="/predict", tags=["Prediction"])

@router.post("/cvr", response_model=CVRPredictionResponse)
def predict_cvr(
    payload: ImpressionInput,
    explain: bool = Query(default=False, description="Include SHAP explanation for prediction"),
    db: Session = Depends(get_db)
):
    """Predict Conversion Rate (CVR) probability given an impression click."""
    service = get_engagement_service()
    res = service.cvr_service.predict(payload.model_dump(), include_explanation=explain)
    PREDICTION_CVR_HIST.observe(res["predicted_cvr"])

    try:
        repo = EngagementRepository(db)
        repo.log_prediction(
            event_id=payload.event_id or "event_unassigned",
            user_id=payload.user_id or "anon",
            campaign_id=payload.campaign_id or "none",
            ad_id=payload.ad_id or "none",
            predicted_ctr=0.0,
            predicted_cvr=res["predicted_cvr"],
            expected_value=0.0,
            model_version=res["model_version"],
            latency_ms=res["latency_ms"],
            features=payload.model_dump()
        )
    except Exception:
        pass

    return CVRPredictionResponse(
        event_id=payload.event_id,
        predicted_cvr=res["predicted_cvr"],
        decision=res["decision"],
        threshold=res["threshold"],
        model_version=res["model_version"],
        latency_ms=res["latency_ms"],
        explanation=res.get("explanation")
    )
