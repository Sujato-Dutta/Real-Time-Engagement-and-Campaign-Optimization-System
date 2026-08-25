import time
from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from src.engagement.monitoring.prometheus_metrics import REQUEST_COUNT, REQUEST_LATENCY
from src.engagement.utils.logging import logger

class PrometheusMetricsMiddleware(BaseHTTPMiddleware):
    """Middleware for recording request latency and counts for Prometheus."""

    async def dispatch(self, request: Request, call_next):
        start_time = time.perf_counter()
        endpoint = request.url.path

        try:
            response = await call_next(request)
            status_code = response.status_code
        except Exception as e:
            status_code = 500
            REQUEST_COUNT.labels(method=request.method, endpoint=endpoint, status=status_code).inc()
            logger.error(f"Request failed on {endpoint}: {e}")
            raise e

        process_time = time.perf_counter() - start_time
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(process_time)
        REQUEST_COUNT.labels(method=request.method, endpoint=endpoint, status=status_code).inc()

        response.headers["X-Process-Time-Ms"] = f"{process_time * 1000.0:.2f}"
        return response
