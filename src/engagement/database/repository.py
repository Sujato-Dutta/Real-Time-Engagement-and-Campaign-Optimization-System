from sqlalchemy.orm import Session
from typing import Dict, Any, List, Optional
import uuid
import datetime
from src.engagement.database.models import PredictionLog, CampaignDecision, ModelVersionRecord, DriftEventRecord
from src.engagement.utils.logging import logger

class EngagementRepository:
    """Repository handling all database operations."""

    def __init__(self, db: Session):
        self.db = db

    def log_prediction(
        self,
        event_id: str,
        user_id: str,
        campaign_id: str,
        ad_id: str,
        predicted_ctr: float,
        predicted_cvr: float,
        expected_value: float,
        model_version: str = "production",
        latency_ms: Optional[float] = None,
        features: Optional[Dict[str, Any]] = None
    ) -> PredictionLog:
        """Insert a single prediction log record."""
        record = PredictionLog(
            event_id=event_id,
            user_id=user_id,
            campaign_id=campaign_id,
            ad_id=ad_id,
            predicted_ctr=float(predicted_ctr),
            predicted_cvr=float(predicted_cvr),
            expected_value=float(expected_value),
            model_version=model_version,
            latency_ms=latency_ms,
            features=features
        )
        self.db.add(record)
        self.db.commit()
        self.db.refresh(record)
        return record

    def log_campaign_decision(self, outcome: Dict[str, Any]) -> CampaignDecision:
        """Insert an optimization outcome batch record."""
        run_id = f"opt_{uuid.uuid4().hex[:8]}"
        record = CampaignDecision(
            run_id=run_id,
            strategy=outcome["strategy"],
            total_budget=outcome["budget"],
            total_spent=outcome["total_spent"],
            budget_utilization_pct=outcome["budget_utilization_pct"],
            impressions_served=outcome["impressions_served"],
            total_candidates=outcome["total_candidates"],
            expected_conversions=outcome["expected_conversions"],
            total_expected_value=outcome["total_expected_value"],
            cost_per_expected_conversion=outcome["cost_per_expected_conversion"],
            expected_roi=outcome["expected_roi"],
            decision_summary=outcome.get("selected_impressions")
        )
        self.db.add(record)
        self.db.commit()
        self.db.refresh(record)
        return record

    def register_model_version(
        self,
        model_name: str,
        version: str,
        metrics: Dict[str, Any],
        calibration_method: str = "none",
        threshold: float = 0.5,
        metadata: Optional[Dict[str, Any]] = None
    ) -> ModelVersionRecord:
        """Save model version registration."""
        record = ModelVersionRecord(
            model_name=model_name,
            version=version,
            roc_auc=metrics.get("roc_auc"),
            pr_auc=metrics.get("pr_auc"),
            brier_score=metrics.get("brier_score"),
            f1_score=metrics.get("f1"),
            calibration_method=calibration_method,
            threshold=threshold,
            metadata_json=metadata
        )
        self.db.add(record)
        self.db.commit()
        self.db.refresh(record)
        return record

    def log_drift_event(self, feature_name: str, psi_score: float, ks_pvalue: float, status: str, details: Optional[Dict[str, Any]] = None) -> DriftEventRecord:
        """Record detected drift event."""
        record = DriftEventRecord(
            feature_name=feature_name,
            psi_score=psi_score,
            ks_pvalue=ks_pvalue,
            drift_status=status,
            details=details
        )
        self.db.add(record)
        self.db.commit()
        self.db.refresh(record)
        return record

    def get_recent_predictions(self, limit: int = 50) -> List[PredictionLog]:
        """Fetch latest predictions."""
        return self.db.query(PredictionLog).order_by(PredictionLog.id.desc()).limit(limit).all()

    def get_recent_decisions(self, limit: int = 20) -> List[CampaignDecision]:
        """Fetch recent campaign optimization runs."""
        return self.db.query(CampaignDecision).order_by(CampaignDecision.id.desc()).limit(limit).all()
