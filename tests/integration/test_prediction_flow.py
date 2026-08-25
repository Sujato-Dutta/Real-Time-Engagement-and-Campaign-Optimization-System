import pytest
import pandas as pd
from src.engagement.data.ingest import ingest_and_split
from src.engagement.features.build_features import build_all_features
from src.engagement.models.train_ctr import train_and_compare_ctr_models
from src.engagement.models.train_cvr import train_and_compare_cvr_models
from src.engagement.services.engagement_service import EngagementService
from src.engagement.utils.paths import ensure_directories

def test_full_training_and_service_flow():
    ensure_directories()
    # Use subset for quick integration test that contains positive and negative examples
    train_df, val_df, test_df = ingest_and_split()
    train_sub = train_df.iloc[:600].copy()
    val_sub = val_df.iloc[:300].copy()
    test_sub = test_df.iloc[:100].copy()

    train_feat, val_feat, test_feat, extractor = build_all_features(train_sub, val_sub, test_sub)

    # Train CTR & CVR models on sample
    ctr_res = train_and_compare_ctr_models(train_feat, val_feat, feature_extractor=extractor, optuna_trials=2, version="test_flow")
    cvr_res = train_and_compare_cvr_models(train_feat, val_feat, feature_extractor=extractor, optuna_trials=2, version="test_flow")

    assert ctr_res["best_model"] is not None
    assert cvr_res["best_model"] is not None

    service = EngagementService(version="test_flow")
    sample_input = {
        "event_id": "test_integ_01",
        "user_id": "u_1",
        "campaign_id": "c_1",
        "ad_id": "a_1",
        "user_segment": "frequent_buyer",
        "preferred_category": "electronics",
        "product_category": "electronics",
        "device_type": "mobile",
        "ad_position": 1,
        "product_price": 99.0,
        "discount_pct": 10.0,
        "ad_quality_score": 0.9,
        "campaign_quality_score": 0.9
    }

    scored = service.score_impression(sample_input)
    assert "predicted_ctr" in scored
    assert "predicted_cvr" in scored
    assert "expected_value" in scored
    assert 0.0 <= scored["predicted_ctr"] <= 1.0
    assert 0.0 <= scored["predicted_cvr"] <= 1.0
    assert scored["expected_value"] >= 0.0
