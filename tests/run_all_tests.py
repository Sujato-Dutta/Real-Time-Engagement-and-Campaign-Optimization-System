import sys
import os
import pytest
from pathlib import Path

# Add project root to sys.path
root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))
sys.path.insert(0, str(root_dir / "src"))

def run():
    print("=" * 60)
    print("Running Real-Time Engagement & Campaign Optimization Test Suite")
    print("=" * 60)
    test_args = [
        str(root_dir / "tests" / "unit" / "test_features.py"),
        str(root_dir / "tests" / "unit" / "test_metrics.py"),
        str(root_dir / "tests" / "unit" / "test_calibration.py"),
        str(root_dir / "tests" / "unit" / "test_optimizer.py"),
        str(root_dir / "tests" / "integration" / "test_database.py"),
        str(root_dir / "tests" / "integration" / "test_prediction_flow.py"),
        str(root_dir / "tests" / "api" / "test_endpoints.py"),
        "-v",
        "-p", "no:cacheprovider",
        "--rootdir", str(root_dir),
    ]
    exit_code = pytest.main(test_args)
    return exit_code

if __name__ == "__main__":
    sys.exit(run())
