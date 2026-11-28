# 📱 Mobile Usage Addiction Level Prediction — End-to-End MLOps Pipeline & Production System

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-Pipeline%20Versioned-945DD6?logo=dvc&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-Tracking%20Enabled-0194E2?logo=mlflow&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Champion%20Serving-F7931E?logo=scikit-learn&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white)
![Pytest](https://img.shields.io/badge/Pytest-7%20Passed-0A9EDC?logo=pytest&logoColor=white)

An end-to-end, reproducible Machine Learning Operations (MLOps) platform for **Mobile Usage Addiction Level Prediction**. It demonstrates data versioning (`DVC`), model training and champion selection (`Scikit-Learn` & `MLflow`), automated quality gating (`pytest`), statistical drift monitoring (`PSI` in [SRC/monitor_drift.py](SRC/monitor_drift.py)), a 3-tab interactive `Streamlit` web application ([app.py](app.py)), and containerized serving ([Dockerfile](Dockerfile)).

---

## 🏛️ System Architecture

```mermaid
flowchart TB
    subgraph CI["1. Automated Testing & Quality Gate"]
        T1["pytest tests/ -v<br/>(7 Unit & Sensitivity Tests)"]
        DVC_R["dvc repro<br/>(Pipeline & Artifacts)"]
        T1 --> DVC_R
    end

    subgraph DATA["2. Data & Feature Pipeline"]
        RAW["data/phone_addiction_dataset.csv<br/>(Age, Gender, Location, Usage & Sleep Hours)"]
        FE["Engineered Feature<br/>Usage_To_Sleep_Ratio"]
        PREP["artifacts/preprocessor.pkl<br/>(ColumnTransformer / Scaling)"]
        RAW --> FE --> PREP
    end

    subgraph MODEL["3. Training & Champion Selection"]
        TRAIN["Candidate Models<br/>(Random Forest / Gradient Boosting / Ridge)"]
        CHAMP["artifacts/best_model.pkl<br/>(Active Production Champion)"]
        EVAL["reports/evaluation_report.json<br/>(Metrics & Selection Rationale)"]
        PREP --> TRAIN --> CHAMP --> EVAL
    end

    subgraph SERVE["4. Serving, Drift Monitoring & Container"]
        APP["app.py (Streamlit 3-Tab Dashboard)<br/>• Live Inference & Latency Logging<br/>• Model Lineage & Metrics<br/>• Data Drift & Monitoring"]
        DRIFT["SRC/monitor_drift.py<br/>(PSI Drift Detection)<br/>-> drift_report.json / .html / drift_alert.md"]
        DOC["Dockerfile<br/>(python:3.11-slim + appuser + HEALTHCHECK)<br/>http://localhost:8501"]
        CHAMP --> APP
        EVAL --> APP
        DRIFT --> APP
        APP --> DOC
    end

📂 Repository Directory Structure
ml_project1/
├── .github/
│   └── workflows/               # CI/CD & automated workflow definitions
├── SRC/
│   └── monitor_drift.py         # PSI-based data drift detection & JSON/HTML/MD report generator
├── tests/
│   ├── __init__.py
│   ├── test_data.py             # Dataset schema, range, and Usage_To_Sleep_Ratio tests
│   ├── test_model.py            # Model artifact loading & sample prediction tests
│   └── test_monitoring.py       # Evaluation report & prediction drift sensitivity tests
├── artifacts/
│   ├── best_model.pkl           # Active champion model artifact
│   └── preprocessor.pkl         # Fitted feature preprocessing pipeline
├── data/
│   └── phone_addiction_dataset.csv
├── reports/
│   ├── drift_report.json        # Structured PSI drift metrics
│   ├── drift_report.html        # Standalone HTML drift report
│   └── drift_alert.md           # Markdown drift alert summary
├── app.py                       # 3-tab Streamlit MLOps serving dashboard
├── Dockerfile                   # Production container image (python:3.11-slim, appuser, HEALTHCHECK)
├── .dockerignore                # Docker build context exclusions
├── dvc.yaml                     # DVC pipeline stages
├── params.yaml                  # Pipeline & model hyperparameters
├── requirements.txt             # Runtime & application dependencies
└── README.md                    # Project documentation

## ⚡ Core MLOps Pillars in this Project

### 1. Data & Pipeline Versioning (DVC)

The pipeline stages and parameters are tracked in [dvc.yaml](dvc.yaml) and [params.yaml](params.yaml). DVC caches intermediate stages and tracks dependencies reproducibly:

```bash
dvc repro
2. Multi-Model Competition & Champion Selection
Instead of relying on a single ad-hoc run, candidate regression models (Random Forest, Gradient Boosting, and Ridge) are evaluated and packaged into the production champion artifact (artifacts/best_model.pkl) alongside the preprocessing pipeline (artifacts/preprocessor.pkl) and evaluation report (reports/evaluation_report.json):

Random Forest Regressor

Gradient Boosting Regressor

Ridge Regression

Automated Selection Criteria & Champion Summary (app.py):

Feature Engineering: Computes Usage_To_Sleep_Ratio from Daily_Usage_Hours and Sleep_Hours alongside demographic and usage attributes (Age, Gender, Location, Screen_On_Time, Social_Media_Hours, Gaming_Hours, Work_Study_Hours, Intellectual_Performance).

Preprocessing & Pipeline Validation: Scales numeric features and encodes categorical attributes via ColumnTransformer / pipeline artifacts without data leakage.

Champion Serving & Sidebar Metadata: Displays the active champion model (random_forest / champion regressor), validation score (0.9568 in dashboard benchmark), test score, inference latency (ms), artifact size (MB), and Selection Rationale in app.py.

3. Continuous Integration & Quality Gates
Automated checks and quality gates validate code, data, and model behavior:

Automated Unit Testing: Runs pytest tests/ -v across tests/test_data.py, tests/test_model.py, and tests/test_monitoring.py (all 7 tests passing).

Pipeline & Artifact Verification: Confirms dataset integrity, Usage_To_Sleep_Ratio calculation, model loading, and valid finite predictions.

Drift Sensitivity Check: Confirms higher addiction scores for heavy daily usage and lower sleep hours.

Containerized Serving Check: Builds Dockerfile (python:3.11-slim, unprivileged appuser, and urllib.request healthcheck on /_stcore/health).

4. Production Monitoring & Data Drift Detection
In app.py, live inference requests are logged in session state with timestamps, key inputs, Usage_To_Sleep_Ratio, predicted score, risk level, and latency (ms) under the Live Inference tab and sidebar Live Monitoring section:

SRC/monitor_drift.py computes Population Stability Index (PSI) across numeric features against the reference baseline (--generate-sample-data and --simulate-drift).

Generates structured reports at reports/drift_report.json, a visual dashboard at reports/drift_report.html, and an incident summary at reports/drift_alert.md.

5. Automated Alerting & Continuous Training (CT)
To guard against silent distribution shift in production:

Drift Alerts: When feature PSI meets or exceeds the configured threshold (0.2 by default), SRC/monitor_drift.py flags the drifted features (Daily_Usage_Hours, Sleep_Hours, Usage_To_Sleep_Ratio during simulated shift) and writes diagnostics to reports/drift_alert.md and reports/drift_report.json.

Dashboard Visibility: Surface drift status, PSI threshold, and feature-level drift metrics directly inside the Data Drift & Monitoring tab in app.py.

Retraining Readiness: When drift persists, refresh pipeline artifacts (dvc repro), re-run pytest tests/ -v, rebuild the Docker image via Dockerfile, and push updates to GitHub.

## 🚀 Quickstart Guide

### 1. Clone & Set Up Python Virtual Environment

```bash
git clone [https://github.com/Rahuljanji/Finalized_Class_MLops.git](https://github.com/Rahuljanji/Finalized_Class_MLops.git)
cd Finalized_Class_MLops

# Create and activate virtual environment
python -m venv myenv
# Windows:
myenv\Scripts\activate
# Linux/macOS:
source myenv/bin/activate

# Install project dependencies
pip install -r requirements.txt

2. Run the Full DVC Pipeline (dvc.yaml)
To reproduce data processing, training, champion selection, and evaluation artifacts (artifacts/best_model.pkl, artifacts/preprocessor.pkl, reports/evaluation_report.json):
dvc repro
Inspect tracked metrics:
dvc metrics show
3.Run the Automated Test Suite (tests/)
pytest tests/ -v
4. Run Production Data Drift Analysis (SRC/monitor_drift.py)
Analyze production/sample traffic distribution against the reference baseline:
# Normal / sample traffic analysis:
python SRC/monitor_drift.py --generate-sample-data

# Simulate distribution shift (triggers drift alert generation):
python SRC/monitor_drift.py --simulate-drift
Open reports/drift_report.html in your browser to inspect the visual drift dashboard, view structured metrics at reports/drift_report.json, or check the generated Markdown alert at reports/drift_alert.md.
5. Launch the Streamlit Production Application (app.py)
streamlit run app.py

Open http://localhost:8501 in your browser. The app features:

📱 Live Inference: Real-time mobile usage addiction score prediction with interactive sliders, Usage_To_Sleep_Ratio, latency tracking, and session inference logging.

📊 Model Lineage & Metrics: Champion artifact details, benchmark table, and evaluation report inspection.

🛡️ Data Drift & Monitoring: Drift alert status, PSI threshold check, and feature-level drift table.

🐳 Docker Deployment (Dockerfile)
The production image is optimized for deployment:

Uses python:3.11-slim with lean runtime dependencies (requirements.txt).

Runs securely under an unprivileged user (appuser).

Built-in container healthcheck via urllib.request.
# Build the Docker image
docker build -t mobile-usage-addiction-mlops:latest .

# Run the container
docker run -d -p 8501:8501 --name mobile-usage-addiction-app mobile-usage-addiction-mlops:latest

# Check container health
docker ps
