import mlflow
import os
from pathlib import Path
from typing import Dict, Any, Optional
from src.engagement.utils.paths import MLFLOW_DIR
from src.engagement.utils.logging import logger

class MLflowExperimentTracker:
    """Manages MLflow experiment runs, metrics, parameters, and artifact logging."""

    def __init__(self, experiment_name: str = "engagement_optimization", tracking_uri: Optional[str] = None):
        os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
        if tracking_uri is None:
            MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
            db_path = (MLFLOW_DIR / "mlflow.db").resolve()
            tracking_uri = f"sqlite:///{db_path}"
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        self.experiment_name = experiment_name
        self.tracking_uri = tracking_uri

    def log_run(
        self,
        run_name: str,
        params: Dict[str, Any],
        metrics: Dict[str, float],
        artifacts: Optional[Dict[str, str]] = None,
        tags: Optional[Dict[str, str]] = None
    ) -> str:
        """Start a run, log parameters/metrics/artifacts, and return run ID."""
        with mlflow.start_run(run_name=run_name) as run:
            if tags:
                mlflow.set_tags(tags)
            for k, v in params.items():
                try:
                    mlflow.log_param(k, str(v))
                except Exception as e:
                    logger.warning(f"Could not log param {k}: {e}")

            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    mlflow.log_metric(k, float(v))

            if artifacts:
                for art_name, art_path in artifacts.items():
                    if Path(art_path).exists():
                        mlflow.log_artifact(art_path)

            run_id = run.info.run_id
            logger.info(f"Logged MLflow run '{run_name}' with ID: {run_id}")
            return run_id
