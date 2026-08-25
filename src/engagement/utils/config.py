import os
import yaml
from pathlib import Path
from typing import Any, Dict
from src.engagement.utils.paths import CONFIGS_DIR, PROJECT_ROOT

def load_yaml(filepath: Path) -> Dict[str, Any]:
    """Load yaml configuration file safely."""
    if not filepath.exists():
        return {}
    with open(filepath, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

def get_config(name: str) -> Dict[str, Any]:
    """Load configuration by name from configs/ directory."""
    path = CONFIGS_DIR / f"{name}.yaml"
    return load_yaml(path)

def get_params() -> Dict[str, Any]:
    """Load params.yaml from project root."""
    path = PROJECT_ROOT / "params.yaml"
    return load_yaml(path)
