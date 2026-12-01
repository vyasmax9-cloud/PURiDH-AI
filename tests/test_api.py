import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYTHONPATH", str(ROOT))

from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

SAMPLE = {
    "Engine_RPM": 700,
    "Lub_Oil_Pressure": 2.49,
    "Fuel_Pressure": 11.79,
    "Coolant_Pressure": 3.18,
    "Lub_Oil_Temperature": 84.14,
    "Coolant_Temperature": 81.63
}

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True

def test_model_info_endpoint():
    response = client.get("/model-info")
    assert response.status_code == 200

def test_single_prediction():
    response = client.post("/predict", json=SAMPLE)
    assert response.status_code == 200

    result = response.json()

    assert "predicted_class" in result
    assert result["predicted_class"] in [0, 1]
    assert result["predicted_condition"] in ["Healthy", "Faulty"]
    assert "class_probabilities" in result
    assert "0" in result["class_probabilities"]
    assert "1" in result["class_probabilities"]
    assert "predicted_class_probability" in result
    assert "processing_time_seconds" in result

def test_batch_prediction():
    response = client.post(
        "/predict/batch",
        json={"records": [SAMPLE, SAMPLE]}
    )
    assert response.status_code == 200
