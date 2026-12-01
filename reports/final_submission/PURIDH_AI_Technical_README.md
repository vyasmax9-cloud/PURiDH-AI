# PURIDH AI

## Project Title
Performance-Optimised Predictive Maintenance with Automated MLOps

## Overview
PURIDH AI is an experimental engine-condition classification and
AI engineering project. It combines machine learning, data pipeline
benchmarking, experiment tracking, model packaging, API inference,
dashboard visualisation and monitoring.

## Dataset
- Records: 19535
- Columns: 7
- Features: 6 engine sensor measurements
- Target: Engine_Condition
- Class 0: Healthy
- Class 1: Faulty

## Sensor Features
- Engine_RPM
- Lub_Oil_Pressure
- Fuel_Pressure
- Coolant_Pressure
- Lub_Oil_Temperature
- Coolant_Temperature

## Main Technologies
- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- MLflow
- FastAPI
- Streamlit
- Plotly
- Parquet
- Google Colab

## Main Project Components
- Data audit and exploratory analysis
- Statistical analysis
- Model training and evaluation
- Data pipeline and inference benchmarks
- MLflow experiment tracking
- Model validation and registry
- FastAPI single and batch inference
- Streamlit dashboard
- Automated monitoring
- End-to-end integration testing

## Important Scope Limitation
The current dataset supports binary engine-condition classification.
It does not contain time-series histories or failure timestamps and
therefore does not directly support remaining-useful-life estimation
or time-to-failure forecasting.

## Main Output Directories
- data/raw/
- data/processed/
- artifacts/
- deployment/model_registry/
- api/
- dashboard/
- reports/results/
- reports/figures/
- reports/final_submission/

## Running the API
Run the FastAPI application in the configured project environment
using the project's API startup procedure.

## Running the Dashboard
Run the Streamlit application using:

    streamlit run dashboard/app.py

## Evaluation
Use the saved model validation, held-out monitoring, HPC benchmark,
API benchmark and integration reports. Do not report unverified
metrics or treat a Colab test as production deployment.

## Generated Documentation
- PURIDH_AI_IIT_Capstone_Report.docx
- PURIDH_AI_IIT_Capstone_Presentation.pptx
- PURIDH_AI_Technical_README.md
