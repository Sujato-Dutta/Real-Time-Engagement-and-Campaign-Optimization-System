from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any

class ImpressionInput(BaseModel):
    event_id: Optional[str] = Field(default="event_001", description="Unique impression identifier")
    timestamp: Optional[str] = Field(default="2026-04-15 14:30:00", description="Event timestamp")
    user_id: Optional[str] = Field(default="u_1001", description="User ID")
    campaign_id: Optional[str] = Field(default="c_201", description="Campaign ID")
    ad_id: Optional[str] = Field(default="a_501", description="Ad ID")
    user_segment: Optional[str] = Field(default="frequent_buyer", description="Behavioral segment")
    preferred_category: Optional[str] = Field(default="electronics", description="Preferred product category")
    product_category: Optional[str] = Field(default="electronics", description="Advertised product category")
    campaign_objective: Optional[str] = Field(default="conversions", description="Campaign objective")
    ad_format: Optional[str] = Field(default="native", description="Ad format")
    region: Optional[str] = Field(default="North_America", description="Geographic region")
    device_type: Optional[str] = Field(default="mobile", description="Device type")
    os: Optional[str] = Field(default="iOS", description="Operating system")
    browser: Optional[str] = Field(default="Safari", description="Browser")
    traffic_source: Optional[str] = Field(default="paid_search", description="Traffic acquisition source")
    ad_position: Optional[int] = Field(default=1, description="Impression rank 1-6")
    session_depth: Optional[int] = Field(default=3, description="Current session page depth")
    prior_page_views: Optional[int] = Field(default=5, description="Prior page views in session")
    time_on_site_sec: Optional[float] = Field(default=120.0, description="Time on site before impression in seconds")
    user_tenure_days: Optional[int] = Field(default=45, description="User account age in days")
    product_price: Optional[float] = Field(default=89.99, description="Product advertised price")
    discount_pct: Optional[float] = Field(default=15.0, description="Discount percentage shown")
    ad_quality_score: Optional[float] = Field(default=0.85, description="Creative quality score 0-1")
    campaign_quality_score: Optional[float] = Field(default=0.90, description="Campaign quality score 0-1")
    bid_cpc: Optional[float] = Field(default=1.20, description="Campaign CPC bid value")
    impression_cost: Optional[float] = Field(default=0.05, description="Cost of serving impression")
    landing_page_load_ms: Optional[float] = Field(default=450.0, description="Landing page load time in ms")

class CTRPredictionResponse(BaseModel):
    event_id: Optional[str]
    predicted_ctr: float
    decision: bool
    threshold: float
    model_version: str
    latency_ms: float
    explanation: Optional[List[Dict[str, Any]]] = None

class CVRPredictionResponse(BaseModel):
    event_id: Optional[str]
    predicted_cvr: float
    decision: bool
    threshold: float
    model_version: str
    latency_ms: float
    explanation: Optional[List[Dict[str, Any]]] = None

class EngagementPredictionResponse(BaseModel):
    event_id: Optional[str]
    predicted_ctr: float
    predicted_cvr: float
    joint_p_conversion: float
    conversion_value: float
    expected_value: float
    ctr_decision: bool
    cvr_decision: bool
    model_version: str
    total_latency_ms: float
    ctr_explanation: Optional[List[Dict[str, Any]]] = None
    cvr_explanation: Optional[List[Dict[str, Any]]] = None

class OptimizationRequest(BaseModel):
    budget: float = Field(default=250.0, description="Total campaign budget in dollars")
    strategy: str = Field(default="calibrated_expected_value", description="Strategy: random, ctr_only, calibrated_expected_value")
    candidates: List[ImpressionInput] = Field(..., description="List of impression candidates to evaluate and allocate")

class OptimizationResponse(BaseModel):
    strategy: str
    budget: float
    total_spent: float
    budget_utilization_pct: float
    impressions_served: int
    total_candidates: int
    expected_clicks: float
    expected_conversions: float
    total_expected_value: float
    cost_per_expected_conversion: float
    expected_roi: float
    selected_impressions: List[Dict[str, Any]]

class HealthResponse(BaseModel):
    status: str
    version: str
    timestamp: str
    database: str
    models_loaded: Dict[str, bool]

class ModelInfoResponse(BaseModel):
    ctr_model: Dict[str, Any]
    cvr_model: Dict[str, Any]
