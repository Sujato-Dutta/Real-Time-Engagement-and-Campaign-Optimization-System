import pytest
from fastapi.testclient import TestClient
from src.engagement.api.main import app

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "version" in data
    assert "models_loaded" in data

def test_metrics_endpoint():
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "http_requests_total" in response.text or "python_info" in response.text or "process_virtual_memory_bytes" in response.text

def test_predict_ctr_endpoint():
    payload = {
        "event_id": "test_e1",
        "user_id": "u_test",
        "campaign_id": "c_test",
        "ad_id": "a_test",
        "user_segment": "frequent_buyer",
        "preferred_category": "electronics",
        "product_category": "electronics",
        "device_type": "mobile",
        "product_price": 75.0,
        "discount_pct": 10.0,
        "ad_position": 1,
        "ad_quality_score": 0.85,
        "campaign_quality_score": 0.90
    }
    response = client.post("/predict/ctr", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "predicted_ctr" in data
    assert "decision" in data
    assert 0.0 <= data["predicted_ctr"] <= 1.0

def test_predict_cvr_endpoint():
    payload = {
        "event_id": "test_e2",
        "user_id": "u_test",
        "campaign_id": "c_test",
        "ad_id": "a_test",
        "user_segment": "frequent_buyer",
        "preferred_category": "electronics",
        "product_category": "electronics",
        "device_type": "mobile",
        "product_price": 75.0,
        "discount_pct": 10.0,
        "ad_position": 1,
        "ad_quality_score": 0.85,
        "campaign_quality_score": 0.90
    }
    response = client.post("/predict/cvr", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "predicted_cvr" in data
    assert "decision" in data
    assert 0.0 <= data["predicted_cvr"] <= 1.0

def test_predict_engagement_endpoint():
    payload = {
        "event_id": "test_e3",
        "user_id": "u_test",
        "campaign_id": "c_test",
        "ad_id": "a_test",
        "user_segment": "frequent_buyer",
        "preferred_category": "electronics",
        "product_category": "electronics",
        "device_type": "mobile",
        "product_price": 120.0,
        "discount_pct": 15.0,
        "ad_position": 1,
        "ad_quality_score": 0.9,
        "campaign_quality_score": 0.95
    }
    response = client.post("/predict/engagement", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "predicted_ctr" in data
    assert "predicted_cvr" in data
    assert "expected_value" in data
    assert data["expected_value"] >= 0.0

def test_optimize_campaign_endpoint():
    payload = {
        "budget": 10.0,
        "strategy": "calibrated_expected_value",
        "candidates": [
            {
                "event_id": "cand_1",
                "campaign_id": "c_1",
                "product_price": 50.0,
                "impression_cost": 1.0,
                "ad_position": 1,
                "preferred_category": "electronics",
                "product_category": "electronics"
            },
            {
                "event_id": "cand_2",
                "campaign_id": "c_2",
                "product_price": 200.0,
                "impression_cost": 1.0,
                "ad_position": 1,
                "preferred_category": "fashion",
                "product_category": "fashion"
            }
        ]
    }
    response = client.post("/optimize/campaign", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "total_spent" in data
    assert "total_expected_value" in data
    assert data["total_spent"] <= 10.0
    assert data["impressions_served"] == 2
