import datetime
from fastapi import APIRouter
from src.engagement.api.schemas import HealthResponse, ModelInfoResponse
from src.engagement.api.dependencies import get_engagement_service
from src.engagement.database.client import DATABASE_URL
from src.engagement.models.serialization import load_model_package

router = APIRouter(tags=["System"])

@router.get("/health", response_model=HealthResponse)
def health():
    """System health check and loaded model status."""
    service = get_engagement_service()
    ctr_loaded = service.ctr_service.model is not None
    cvr_loaded = service.cvr_service.model is not None

    return HealthResponse(
        status="healthy" if (ctr_loaded and cvr_loaded) else "degraded",
        version="1.0.0",
        timestamp=datetime.datetime.utcnow().isoformat(),
        database="connected" if DATABASE_URL else "not_configured",
        models_loaded={
            "ctr_model": ctr_loaded,
            "cvr_model": cvr_loaded,
        }
    )

@router.get("/model-info", response_model=ModelInfoResponse)
def model_info():
    """Returns active model metadata, thresholds, and calibration configurations."""
    service = get_engagement_service()
    return ModelInfoResponse(
        ctr_model=service.ctr_service.metadata,
        cvr_model=service.cvr_service.metadata
    )
