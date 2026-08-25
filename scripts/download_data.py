import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.engagement.data.download import load_raw_dataset
from src.engagement.data.validate import validate_dataset
from src.engagement.utils.logging import logger

def main():
    logger.info("Checking and validating dataset...")
    df = load_raw_dataset()
    report = validate_dataset(df)
    if report["is_valid"]:
        logger.info(f"Dataset check SUCCESS: {len(df)} rows loaded.")
    else:
        logger.error(f"Dataset check FAILED: {report['errors']}")
        sys.exit(1)

if __name__ == "__main__":
    main()
