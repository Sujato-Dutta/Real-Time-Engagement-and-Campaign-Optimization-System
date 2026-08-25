import pytest
import pandas as pd
import numpy as np
from src.engagement.features.behavioral import compute_behavioral_features
from src.engagement.features.aggregates import HistoricalFeatureExtractor

def test_compute_behavioral_features():
    df = pd.DataFrame([{
        "timestamp": "2026-04-15 14:30:00",
        "product_price": 100.0,
        "discount_pct": 20.0,
        "session_depth": 4,
        "prior_page_views": 3,
        "ad_quality_score": 0.8,
        "campaign_quality_score": 0.9,
        "preferred_category": "electronics",
        "product_category": "electronics"
    }])

    res = compute_behavioral_features(df)
    assert "effective_price" in res.columns
    assert res["effective_price"].iloc[0] == pytest.approx(80.0)
    assert res["engagement_depth_ratio"].iloc[0] == pytest.approx(1.0)
    assert res["quality_interaction"].iloc[0] == pytest.approx(0.72)
    assert res["is_preferred_category_match"].iloc[0] == 1
    assert res["hour_of_day"].iloc[0] == 14

def test_leakage_safe_historical_extractor():
    # User with 3 sequential events: impression1 (no click), impression2 (click), impression3
    df = pd.DataFrame([
        {"timestamp": "2026-01-01 10:00:00", "user_id": "u1", "campaign_id": "c1", "ad_id": "a1", "product_category": "cat1", "clicked": 0, "converted": 0},
        {"timestamp": "2026-01-01 12:00:00", "user_id": "u1", "campaign_id": "c1", "ad_id": "a1", "product_category": "cat1", "clicked": 1, "converted": 1},
        {"timestamp": "2026-01-01 14:00:00", "user_id": "u1", "campaign_id": "c1", "ad_id": "a1", "product_category": "cat1", "clicked": 0, "converted": 0},
    ])

    extractor = HistoricalFeatureExtractor(smoothing_weight=1.0)
    transformed = extractor.fit_transform(df)

    # First event MUST have 0 historical impressions
    assert transformed["user_hist_impressions"].iloc[0] == 0
    assert transformed["user_hist_clicks"].iloc[0] == 0

    # Second event MUST have 1 historical impression and 0 clicks (since event 1 had no click)
    assert transformed["user_hist_impressions"].iloc[1] == 1
    assert transformed["user_hist_clicks"].iloc[1] == 0

    # Third event MUST have 2 historical impressions and 1 click (from event 2)
    assert transformed["user_hist_impressions"].iloc[2] == 2
    assert transformed["user_hist_clicks"].iloc[2] == 1
    assert transformed["user_hist_conversions"].iloc[2] == 1
