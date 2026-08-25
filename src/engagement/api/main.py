from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.engagement.api.middleware import PrometheusMetricsMiddleware
from src.engagement.api.routes import ctr, cvr, engagement, optimize, health, metrics
from src.engagement.database.client import init_db
from src.engagement.utils.paths import ensure_directories
from src.engagement.utils.logging import logger

def create_app() -> FastAPI:
    """FastAPI Application Factory."""
    ensure_directories()
    init_db()

    app = FastAPI(
        title="Real-Time Engagement & Campaign Optimization System",
        description="Production ML API for CTR/CVR prediction, calibration, and constrained campaign budget optimization.",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc"
    )

    # CORS configuration to allow Cloudflare Pages frontend
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Prometheus Metrics Middleware
    app.add_middleware(PrometheusMetricsMiddleware)

    # Register Routers
    app.include_router(ctr.router)
    app.include_router(cvr.router)
    app.include_router(engagement.router)
    app.include_router(optimize.router)
    app.include_router(health.router)
    app.include_router(metrics.router)

    logger.info("FastAPI Application initialized successfully.")
    return app

app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.engagement.api.main:app", host="0.0.0.0", port=8000, reload=True)
