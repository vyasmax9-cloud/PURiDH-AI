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

    assert "prediction" in result


def test_batch_prediction():
    response = client.post(
        "/predict/batch",
        json={"records": [SAMPLE, SAMPLE]}
    )

    assert response.status_code == 200
