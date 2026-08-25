from sqlalchemy import Column, Integer, String, Float, DateTime, JSON, Boolean, Text
from sqlalchemy.ext.declarative import declarative_base
import datetime

Base = declarative_base()

class PredictionLog(Base):
    """Stores individual impression scoring requests."""
    __tablename__ = "prediction_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(String(100), index=True)
    user_id = Column(String(100), index=True)
    campaign_id = Column(String(100), index=True)
    ad_id = Column(String(100), index=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    predicted_ctr = Column(Float, nullable=False)
    predicted_cvr = Column(Float, nullable=False)
    expected_value = Column(Float, nullable=False)
    model_version = Column(String(50), default="production")
    latency_ms = Column(Float, nullable=True)
    features = Column(JSON, nullable=True)

class CampaignDecision(Base):
    """Stores campaign optimization batch allocations."""
    __tablename__ = "campaign_decisions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(String(100), index=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    strategy = Column(String(50), nullable=False)
    total_budget = Column(Float, nullable=False)
    total_spent = Column(Float, nullable=False)
    budget_utilization_pct = Column(Float, nullable=False)
    impressions_served = Column(Integer, nullable=False)
    total_candidates = Column(Integer, nullable=False)
    expected_conversions = Column(Float, nullable=False)
    total_expected_value = Column(Float, nullable=False)
    cost_per_expected_conversion = Column(Float, nullable=False)
    expected_roi = Column(Float, nullable=False)
    decision_summary = Column(JSON, nullable=True)

class ModelVersionRecord(Base):
    """Stores registered model metadata and metrics."""
    __tablename__ = "model_version_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_name = Column(String(50), nullable=False)  # 'ctr' or 'cvr'
    version = Column(String(50), nullable=False)     # 'production', 'challenger', 'v1'
    status = Column(String(20), default="active")
    registered_at = Column(DateTime, default=datetime.datetime.utcnow)
    roc_auc = Column(Float, nullable=True)
    pr_auc = Column(Float, nullable=True)
    brier_score = Column(Float, nullable=True)
    f1_score = Column(Float, nullable=True)
    calibration_method = Column(String(50), nullable=True)
    threshold = Column(Float, nullable=True)
    metadata_json = Column(JSON, nullable=True)

class DriftEventRecord(Base):
    """Stores detected data drift incidents."""
    __tablename__ = "drift_event_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    detected_at = Column(DateTime, default=datetime.datetime.utcnow)
    feature_name = Column(String(100), nullable=False)
    psi_score = Column(Float, nullable=False)
    ks_pvalue = Column(Float, nullable=False)
    drift_status = Column(String(50), nullable=False)
    details = Column(JSON, nullable=True)
