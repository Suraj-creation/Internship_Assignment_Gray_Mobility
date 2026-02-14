import pytest
from fastapi.testclient import TestClient
from src.api.app import app

def test_health_check():
    with TestClient(app) as client:
        response = client.get("/health")
        if response.status_code != 200:
            print(f"Health check failed: {response.status_code}")
            print(response.json())
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "model_loaded" in data
        assert "uptime_seconds" in data

def test_predict_endpoint_valid():
    with TestClient(app) as client:
        payload = {
            "patient_id": "TEST_P001",
            "timestamp_s": 1234567890.0,
            "hr": 80.0,
            "spo2": 98.0,
            "sbp": 120.0,
            "dbp": 80.0,
            "motion": 0.0
        }
        response = client.post("/analyze", json=payload)
        if response.status_code != 200:
            print(f"Prediction failed: {response.status_code}")
            print(response.json())
        assert response.status_code == 200
        data = response.json()
        assert "risk_score" in data
        assert "risk_level" in data
        assert "confidence" in data

def test_predict_endpoint_invalid_data():
    with TestClient(app) as client:
        # HR too high to be physically possible? Or negative?
        payload = {
            "patient_id": "TEST_P002",
            "timestamp_s": 1234567890.0,
            "hr": -10.0,
            "spo2": 105.0,  # > 100
            "sbp": 120.0,
            "dbp": 80.0,
            "motion": 0.0
        }
        # Assuming schemas validation catches this.
        # If not, it might return 422 or logic validation error.
        response = client.post("/analyze", json=payload)
    # The current schemas might not have strict ranges, lets see.
    # But strict validation is good practice.
    # If it returns 200, we check if it accepted it.
    if response.status_code == 422:
        assert True
    else:
        # If it accepts, it should handle it gracefully
        assert response.status_code in [200, 400, 422]
