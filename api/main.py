
# ============================================================
# PURIDH AI — FASTAPI PREDICTION SERVICE
# Version 1.0.0
# ============================================================

import os
import time
import joblib
import numpy as np

from pathlib import Path
from datetime import datetime, timezone
from typing import List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "deployment"
    / "model_registry"
    / "1.0.0"
    / "puridh_ai_model.pkl"
)

SCALER_PATH = (
    PROJECT_ROOT
    / "deployment"
    / "model_registry"
    / "1.0.0"
    / "standard_scaler.pkl"
)

MODEL_VERSION = "1.0.0"

# ------------------------------------------------------------
# 2. INITIALISE API
# ------------------------------------------------------------

app = FastAPI(
    title="PURIDH AI Predictive Maintenance API",
    description=(
        "AI-powered engine condition classification "
        "using industrial sensor data."
    ),
    version=MODEL_VERSION
)

# ------------------------------------------------------------
# 3. LOAD MODEL
# ------------------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Packaged model not found: {MODEL_PATH}"
    )

model_package = joblib.load(MODEL_PATH)

model = model_package["model"]

FEATURES = model_package["features"]

TARGET = model_package["target"]

MODEL_NAME = model_package["model_name"]

REQUIRES_SCALING = model_package["requires_scaling"]

scaler = None

if REQUIRES_SCALING:

    if not SCALER_PATH.exists():
        raise FileNotFoundError(
            "Required scaler was not found."
        )

    scaler = joblib.load(SCALER_PATH)

print("PURIDH AI model loaded successfully.")
print("Model:", MODEL_NAME)
print("Version:", MODEL_VERSION)

# ------------------------------------------------------------
# 4. INPUT DATA VALIDATION
# ------------------------------------------------------------

class EngineSensorInput(BaseModel):

    Engine_RPM: float = Field(
        ..., ge=0, le=10000
    )

    Lub_Oil_Pressure: float = Field(
        ..., ge=0, le=100
    )

    Fuel_Pressure: float = Field(
        ..., ge=0, le=100
    )

    Coolant_Pressure: float = Field(
        ..., ge=0, le=100
    )

    Lub_Oil_Temperature: float = Field(
        ..., ge=-50, le=300
    )

    Coolant_Temperature: float = Field(
        ..., ge=-50, le=300
    )


class BatchEngineInput(BaseModel):

    records: List[EngineSensorInput] = Field(
        ..., min_length=1, max_length=500
    )

# ------------------------------------------------------------
# 5. HEALTH CHECK ENDPOINT
# ------------------------------------------------------------

@app.get("/")
def home():

    return {
        "project": "PURIDH AI",
        "message": "Predictive Maintenance API is running",
        "model": MODEL_NAME,
        "version": MODEL_VERSION,
        "status": "healthy"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat()
    }

# ------------------------------------------------------------
# 6. SINGLE PREDICTION ENDPOINT
# ------------------------------------------------------------

@app.post("/predict")
def predict(data: EngineSensorInput):

    try:

        start_time = time.perf_counter()

        input_data = np.array([[
            data.Engine_RPM,
            data.Lub_Oil_Pressure,
            data.Fuel_Pressure,
            data.Coolant_Pressure,
            data.Lub_Oil_Temperature,
            data.Coolant_Temperature
        ]], dtype=float)

        if not np.isfinite(input_data).all():
            raise HTTPException(
                status_code=422,
                detail="Sensor values must be finite."
            )

        # Apply preprocessing when required.
        if REQUIRES_SCALING:
            input_data = scaler.transform(input_data)

        # Predict engine condition.
        prediction = int(model.predict(input_data)[0])

        probabilities = model.predict_proba(
            input_data
        )[0]

        class_probabilities = {
            str(int(class_label)): float(probability)
            for class_label, probability
            in zip(model.classes_, probabilities)
        }

        processing_time = (
            time.perf_counter() - start_time
        )

        condition = (
            "Faulty"
            if prediction == 1
            else "Healthy"
        )

        return {
            "project": "PURIDH AI",
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
            "predicted_class": prediction,
            "predicted_condition": condition,
            "class_probabilities": class_probabilities,
            "predicted_class_probability": float(
                class_probabilities[str(prediction)]
            ),
            "processing_time_seconds": float(
                processing_time
            ),
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat()
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )

# ------------------------------------------------------------
# 7. BATCH PREDICTION ENDPOINT
# ------------------------------------------------------------

@app.post("/predict/batch")
def predict_batch(data: BatchEngineInput):

    try:

        start_time = time.perf_counter()

        records = [
            [
                item.Engine_RPM,
                item.Lub_Oil_Pressure,
                item.Fuel_Pressure,
                item.Coolant_Pressure,
                item.Lub_Oil_Temperature,
                item.Coolant_Temperature
            ]
            for item in data.records
        ]

        input_array = np.asarray(
            records,
            dtype=float
        )

        if not np.isfinite(input_array).all():
            raise HTTPException(
                status_code=422,
                detail="All sensor values must be finite."
            )

        if REQUIRES_SCALING:
            input_array = scaler.transform(input_array)

        predictions = model.predict(input_array)

        probabilities = model.predict_proba(input_array)

        results = []

        for prediction, probability in zip(
            predictions,
            probabilities
        ):

            prediction = int(prediction)

            class_probabilities = {
                str(int(class_label)): float(prob)
                for class_label, prob
                in zip(model.classes_, probability)
            }

            results.append({
                "predicted_class": prediction,
                "predicted_condition": (
                    "Faulty" if prediction == 1 else "Healthy"
                ),
                "class_probabilities": class_probabilities
            })

        processing_time = (
            time.perf_counter() - start_time
        )

        return {
            "project": "PURIDH AI",
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
            "records_processed": len(results),
            "predictions": results,
            "total_processing_time_seconds": float(
                processing_time
            ),
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat()
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Batch prediction failed: {str(error)}"
        )

# ------------------------------------------------------------
# 8. MODEL INFORMATION ENDPOINT
# ------------------------------------------------------------

@app.get("/model-info")
def model_info():

    return {
        "project": "PURIDH AI",
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "features": FEATURES,
        "target": TARGET,
        "requires_scaling": REQUIRES_SCALING,
        "supported_endpoints": [
            "/predict",
            "/predict/batch",
            "/health",
            "/model-info"
        ]
    }
