from functools import lru_cache
from typing import Generator
from sqlalchemy.orm import Session
from src.engagement.services.ctr_service import CTRService
from src.engagement.services.cvr_service import CVRService
from src.engagement.services.engagement_service import EngagementService
from src.engagement.services.optimization_service import OptimizationService
from src.engagement.database.client import SessionLocal, get_db
from src.engagement.database.repository import EngagementRepository

_engagement_service = None
_optimization_service = None

def get_engagement_service() -> EngagementService:
    """Singleton getter for engagement service."""
    global _engagement_service
    if _engagement_service is None:
        _engagement_service = EngagementService(version="production")
    return _engagement_service

def get_optimization_service() -> OptimizationService:
    """Singleton getter for optimization service."""
    global _optimization_service
    if _optimization_service is None:
        _optimization_service = OptimizationService(version="production")
    return _optimization_service

def get_repository(db: Session = None) -> EngagementRepository:
    """Get DB repository instance."""
    if db is None:
        db = SessionLocal()
    return EngagementRepository(db)
