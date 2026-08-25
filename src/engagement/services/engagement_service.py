import time
from typing import Dict, Any, List, Optional
from src.engagement.services.ctr_service import CTRService
from src.engagement.services.cvr_service import CVRService
from src.engagement.optimization.expected_value import compute_expected_value
from src.engagement.utils.logging import logger

class EngagementService:
    """Combines CTR and CVR services for holistic real-time engagement and expected value scoring."""

    def __init__(self, version: str = "production"):
        self.ctr_service = CTRService(version=version)
        self.cvr_service = CVRService(version=version)
        self.version = version

    def score_impression(self, data: Dict[str, Any], include_explanation: bool = False) -> Dict[str, Any]:
        """Compute CTR, CVR, joint conversion probability, and expected dollar value."""
        t0 = time.perf_counter()

        ctr_res = self.ctr_service.predict(data, include_explanation=include_explanation)
        cvr_res = self.cvr_service.predict(data, include_explanation=include_explanation)

        p_ctr = ctr_res["predicted_ctr"]
        p_cvr = cvr_res["predicted_cvr"]
        joint_p_conversion = p_ctr * p_cvr

        price = float(data.get("product_price", 50.0))
        discount = float(data.get("discount_pct", 0.0))
        conversion_value = price * (1.0 - discount / 100.0) * 0.35  # value proxy
        expected_val = float(compute_expected_value(p_ctr, p_cvr, conversion_value))

        t1 = time.perf_counter()
        total_latency_ms = (t1 - t0) * 1000.0

        return {
            "predicted_ctr": p_ctr,
            "predicted_cvr": p_cvr,
            "joint_p_conversion": float(joint_p_conversion),
            "conversion_value": float(conversion_value),
            "expected_value": expected_val,
            "ctr_decision": ctr_res["decision"],
            "cvr_decision": cvr_res["decision"],
            "model_version": self.version,
            "total_latency_ms": total_latency_ms,
            "ctr_explanation": ctr_res.get("explanation"),
            "cvr_explanation": cvr_res.get("explanation")
        }
