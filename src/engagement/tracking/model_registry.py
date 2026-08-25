from typing import Dict, Any, List
from src.engagement.models.serialization import load_model_package, save_model_package
from src.engagement.utils.logging import logger
import shutil

class ModelRegistry:
    """Manages model lifecycle stages: Challenger vs. Production."""

    @staticmethod
    def get_production_model(model_name: str) -> Dict[str, Any]:
        """Load current production model package."""
        return load_model_package(model_name, version="production")

    @staticmethod
    def get_challenger_model(model_name: str) -> Dict[str, Any]:
        """Load challenger model package."""
        return load_model_package(model_name, version="challenger")

    @staticmethod
    def promote_challenger_to_production(model_name: str) -> bool:
        """Promote challenger model directory to production."""
        challenger = load_model_package(model_name, version="challenger")
        prod_path = challenger["path"].parent / "production"
        challenger_path = challenger["path"]

        # Copy all files
        prod_path.mkdir(parents=True, exist_ok=True)
        for item in challenger_path.iterdir():
            if item.is_file():
                shutil.copy2(item, prod_path / item.name)

        logger.info(f"Promoted {model_name} challenger to production.")
        return True
