from typing import Dict, Any, List
import numpy as np

def check_latency_sla(latencies_ms: List[float], p95_threshold_ms: float = 50.0) -> Dict[str, Any]:
    """Check whether p95 inference latency satisfies configured SLA."""
    if not latencies_ms:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "sla_passed": True}

    arr = np.array(latencies_ms)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))

    return {
        "p50_ms": p50,
        "p95_ms": p95,
        "p95_threshold_ms": p95_threshold_ms,
        "sla_passed": bool(p95 <= p95_threshold_ms)
    }
