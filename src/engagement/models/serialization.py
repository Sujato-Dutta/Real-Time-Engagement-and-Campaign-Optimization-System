import joblib
import json
from pathlib import Path
from typing import Dict, Any, Optional
from src.engagement.utils.paths import MODELS_DIR
from src.engagement.utils.logging import logger

def save_model_package(
    model: Any,
    model_name: str,
    version: str,
    metadata: Dict[str, Any],
    feature_extractor: Optional[Any] = None,
    threshold: float = 0.5,
    calibration_method: str = "none"
) -> Path:
    """Save model pipeline, metadata, and artifacts to models directory."""
    target_dir = MODELS_DIR / model_name / version
    target_dir.mkdir(parents=True, exist_ok=True)

    model_path = target_dir / "model.joblib"
    meta_path = target_dir / "metadata.json"
    extractor_path = target_dir / "feature_extractor.joblib"

    joblib.dump(model, model_path)
    if feature_extractor is not None:
        joblib.dump(feature_extractor, extractor_path)

    full_metadata = {
        "model_name": model_name,
        "version": version,
        "threshold": threshold,
        "calibration_method": calibration_method,
        **metadata
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(full_metadata, f, indent=2, default=str)

    logger.info(f"Saved {model_name} ({version}) package to {target_dir}")
    return target_dir

def load_model_package(model_name: str, version: str = "production") -> Dict[str, Any]:
    """Load model pipeline, feature extractor, and metadata."""
    target_dir = MODELS_DIR / model_name / version
    if not target_dir.exists():
        raise FileNotFoundError(f"Model package not found at {target_dir}")

    model_path = target_dir / "model.joblib"
    meta_path = target_dir / "metadata.json"
    extractor_path = target_dir / "feature_extractor.joblib"

    model = joblib.load(model_path)
    metadata = {}
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    extractor = None
    if extractor_path.exists():
        extractor = joblib.load(extractor_path)

    return {
        "model": model,
        "metadata": metadata,
        "feature_extractor": extractor,
        "threshold": metadata.get("threshold", 0.5),
        "calibration_method": metadata.get("calibration_method", "none"),
        "path": target_dir
    }
