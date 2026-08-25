from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
CONFIGS_DIR = PROJECT_ROOT / "configs"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"
MLFLOW_DIR = PROJECT_ROOT / "mlflow"
FRONTEND_DIR = PROJECT_ROOT / "frontend"

def ensure_directories():
    """Ensure all required runtime directories exist."""
    for p in [
        DATA_DIR,
        DATA_DIR / "processed",
        CONFIGS_DIR,
        MODELS_DIR / "ctr" / "production",
        MODELS_DIR / "ctr" / "challenger",
        MODELS_DIR / "cvr" / "production",
        MODELS_DIR / "cvr" / "challenger",
        REPORTS_DIR / "figures",
        REPORTS_DIR / "metrics",
        REPORTS_DIR / "calibration",
        REPORTS_DIR / "optimization",
        MLFLOW_DIR / "artifacts",
    ]:
        p.mkdir(parents=True, exist_ok=True)
