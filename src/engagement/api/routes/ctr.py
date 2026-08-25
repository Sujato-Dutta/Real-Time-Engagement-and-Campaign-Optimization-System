from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from src.engagement.api.schemas import ImpressionInput, CTRPredictionResponse
from src.engagement.api.dependencies import get_engagement_service, get_db
from src.engagement.database.repository import EngagementRepository
from src.engagement.monitoring.prometheus_metrics import PREDICTION_CTR_HIST

router = APIRouter(prefix="/predict", tags=["Prediction"])

@router.post("/ctr", response_model=CTRPredictionResponse)
def predict_ctr(
    payload: ImpressionInput,
    explain: bool = Query(default=False, description="Include SHAP explanation for prediction"),
    db: Session = Depends(get_db)
):
    """Predict Click-Through Rate (CTR) probability for an impression."""
    service = get_engagement_service()
    res = service.ctr_service.predict(payload.model_dump(), include_explanation=explain)
    PREDICTION_CTR_HIST.observe(res["predicted_ctr"])

    # Log to DB asynchronously/synchronously
    try:
        repo = EngagementRepository(db)
        repo.log_prediction(
            event_id=payload.event_id or "event_unassigned",
            user_id=payload.user_id or "anon",
            campaign_id=payload.campaign_id or "none",
            ad_id=payload.ad_id or "none",
            predicted_ctr=res["predicted_ctr"],
            predicted_cvr=0.0,
            expected_value=0.0,
            model_version=res["model_version"],
            latency_ms=res["latency_ms"],
            features=payload.model_dump()
        )
    except Exception:
        pass

    return CTRPredictionResponse(
        event_id=payload.event_id,
        predicted_ctr=res["predicted_ctr"],
        decision=res["decision"],
        threshold=res["threshold"],
        model_version=res["model_version"],
        latency_ms=res["latency_ms"],
        explanation=res.get("explanation")
    )
