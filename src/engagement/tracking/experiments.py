from typing import Dict, Any
from src.engagement.tracking.mlflow_tracker import MLflowExperimentTracker

def track_training_experiment(
    model_name: str,
    version: str,
    params: Dict[str, Any],
    val_metrics: Dict[str, float],
    test_metrics: Dict[str, float],
    artifacts: Dict[str, str]
) -> str:
    """Helper to log full model training lifecycle run to MLflow."""
    tracker = MLflowExperimentTracker()
    all_metrics = {f"val_{k}": v for k, v in val_metrics.items()}
    all_metrics.update({f"test_{k}": v for k, v in test_metrics.items()})

    run_id = tracker.log_run(
        run_name=f"{model_name}_{version}",
        params=params,
        metrics=all_metrics,
        artifacts=artifacts,
        tags={"model_name": model_name, "version": version}
    )
    return run_id
