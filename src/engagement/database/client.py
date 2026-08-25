import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from src.engagement.database.models import Base
from src.engagement.utils.paths import DATA_DIR
from src.engagement.utils.logging import logger

def get_database_url() -> str:
    """Return configured database URL or fallback to local SQLite."""
    env_url = os.getenv("DATABASE_URL")
    if env_url:
        return env_url
    db_file = DATA_DIR / "engagement_system.db"
    return f"sqlite:///{db_file.resolve()}"

# Global engine and sessionmaker
DATABASE_URL = get_database_url()
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args, echo=False)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def get_db():
    """FastAPI Dependency for database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def init_db():
    """Create all database tables."""
    try:
        Base.metadata.create_all(bind=engine)
        logger.info(f"Database initialized with schema on {DATABASE_URL}")
    except Exception as e:
        logger.error(f"Error initializing database: {e}")
