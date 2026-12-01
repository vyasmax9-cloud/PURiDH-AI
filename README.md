# PURIDH AI
## Performance-Optimised Predictive Maintenance with Automated MLOps

### Project Overview

PURIDH AI is an individual IIT capstone project that develops a
machine-learning-based engine condition classification system.

The project combines predictive maintenance, data pipeline optimisation,
automated ML testing, API deployment architecture and performance
benchmarking.

The system analyses six engine sensor measurements and predicts whether
the engine condition is Healthy (0) or Faulty (1).

### Project Objectives

1. Develop a reproducible machine learning workflow.
2. Analyse and validate engine sensor data.
3. Compare machine learning models.
4. Optimise data loading and preprocessing.
5. Track experiments and model validation.
6. Automate software testing through GitHub Actions.
7. Provide prediction access through FastAPI.
8. Provide a Streamlit dashboard.
9. Benchmark pipeline and inference performance.

### Project Topics

**Topic 5 – Data Pipeline Optimisation**
- CSV and Parquet pipeline comparison.
- Cached data loading.
- Parallel processing experiments.
- Throughput and speedup analysis.

**Topic 7 – Automated MLOps**
- Reproducible model packaging.
- Model validation and experiment tracking.
- Version-controlled source code.
- Automated GitHub Actions testing.

**Topic 8 – Application Performance Engineering**
- API response-time benchmarking.
- Prediction performance analysis.
- Resource and monitoring reports.
- Performance visualisations.

### Dataset

The project uses the original engine predictive maintenance CSV.

Dataset dimensions: 19,535 rows and 7 columns.

Features:
- Engine_RPM
- Lub_Oil_Pressure
- Fuel_Pressure
- Coolant_Pressure
- Lub_Oil_Temperature
- Coolant_Temperature

Target:
- Engine_Condition

Target classes:
- 0 = Healthy
- 1 = Faulty

The original dataset is retained as the project data source.

### Baseline Model Results

The initial XGBoost baseline evaluation reported:

| Metric | Result |
|---|---:|
| Accuracy | 66.24% |
| Precision | 69.55% |
| Recall | 82.62% |
| F1-score | 75.52% |
| Balanced Accuracy | 60.46% |
| ROC-AUC | 69.38% |

These are baseline evaluation results. They are not a guarantee of
future or production performance. The project also evaluates a
validation-selected classification threshold separately.

### Data Pipeline Benchmark

The recorded pipeline experiment reported:

| Method | Processing time |
|---|---:|
| Baseline CSV | 0.016657 seconds |
| Cached Parquet | 0.009457 seconds |
| Parallel Parquet | 0.013812 seconds |

In this experiment, cached Parquet was approximately 43.23% faster
than the baseline CSV measurement.

The parallel Parquet result was approximately 17.08% faster than
the baseline. These results are specific to the recorded experiment
and hardware environment.

### Application Architecture

- FastAPI provides health, model information, single prediction
  and batch prediction endpoints.
- Streamlit provides an interactive project dashboard.
- The trained model is packaged in the model registry directory.
- Automated tests validate project assets and API behaviour.
- GitHub Actions runs the automated tests on pushes and pull requests.

### Repository Structure

```text
PURiDH-AI/
├── .github/
│   └── workflows/
│       └── ci.yml
├── api/
│   └── main.py
├── dashboard/
│   └── app.py
├── data/
│   └── raw/
├── deployment/
│   └── model_registry/
│       └── 1.0.0/
├── reports/
├── tests/
├── benchmarks/
├── requirements.txt
├── pytest.ini
└── README.md
```

### Installation

Use Python 3.11 or a compatible Python environment.

```bash
git clone https://github.com/vyasmax9-cloud/PURiDH-AI.git
cd PURIDH_AI

python -m venv .venv
```

Activate the environment:

Windows:
```bash
.venv\Scripts\activate
```

Linux or macOS:
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Run Automated Tests

```bash
pytest tests/ -v
```

### Run the FastAPI Application

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

API documentation:

```text
http://localhost:8000/docs
```

### Run the Dashboard

In another terminal:

```bash
streamlit run dashboard/app.py
```

### GitHub Actions

The workflow at `.github/workflows/ci.yml` runs on pushes to
the main branch and pull requests targeting main.

It installs dependencies, checks Python syntax and executes
the automated test suite.

The GitHub Actions result will be verifiable after the first
successful repository push.

### Scope and Limitations

This dataset supports engine condition classification from
sensor measurements. It does not provide time-series history,
failure timestamps or remaining-useful-life labels.

Therefore, this project does not claim to calculate the exact
time remaining before an engine failure.

Benchmark results depend on the execution environment.
Local Colab API testing is not equivalent to a public,
production-hosted deployment.

### Project Status

The local automated test suite has passed in the Colab
staging environment. GitHub Actions and public deployment
must be verified separately after repository upload.

### Author

Individual IIT Capstone Project
PURIDH AI
