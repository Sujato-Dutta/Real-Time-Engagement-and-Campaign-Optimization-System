import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from src.engagement.database.models import Base
from src.engagement.database.repository import EngagementRepository

@pytest.fixture
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()

def test_database_logging(db_session):
    repo = EngagementRepository(db_session)
    record = repo.log_prediction(
        event_id="test_001",
        user_id="u_99",
        campaign_id="c_10",
        ad_id="a_01",
        predicted_ctr=0.25,
        predicted_cvr=0.30,
        expected_value=4.50,
        model_version="test"
    )
    assert record.id is not None
    assert record.event_id == "test_001"
    assert record.predicted_ctr == 0.25

    recent = repo.get_recent_predictions(limit=10)
    assert len(recent) == 1
    assert recent[0].event_id == "test_001"
