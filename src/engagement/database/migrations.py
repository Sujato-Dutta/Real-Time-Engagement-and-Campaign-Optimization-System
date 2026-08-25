from src.engagement.database.client import init_db
from src.engagement.utils.logging import logger

def run_migrations():
    """Run database schema migration/creation."""
    logger.info("Running database migrations...")
    init_db()
    logger.info("Database schema setup complete.")

if __name__ == "__main__":
    run_migrations()
