# Real-Time Engagement & Campaign Optimization System

[![CI Pipeline](https://github.com/your-org/realtime-engagement-optimization/actions/workflows/ci.yml/badge.svg)](https://github.com/your-org/realtime-engagement-optimization/actions/workflows/ci.yml)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110.0-009688.svg?logo=fastapi)](https://fastapi.tiangolo.com)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4+-F7931E.svg?logo=scikitlearn)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-Primary-118833.svg)](https://xgboost.readthedocs.io)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2.svg?logo=mlflow)](https://mlflow.org)
[![Prometheus](https://img.shields.io/badge/Prometheus-Metrics-E6522C.svg?logo=prometheus)](https://prometheus.io)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg?logo=docker)](https://www.docker.com)

A production-grade, real-time ML platform that predicts **Click-Through Rate (CTR)** and **Post-Click Conversion Rate (CVR)** from user, campaign, creative, and contextual features, calibrates prediction probabilities, and uses expected value scoring to optimize campaign ad allocations under budget constraints.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    subgraph Client ["Client & Frontend Layer (Cloudflare Pages)"]
        UI["Vanilla JS / CSS Modern UI"]
        API_REQ["Real-Time Inference & Optimization Requests"]
    end

    subgraph Serving ["FastAPI Backend (Render Free / Docker)"]
        RT_CTR["/predict/ctr"]
        RT_CVR["/predict/cvr"]
        RT_ENG["/predict/engagement"]
        OPT["/optimize/campaign"]
        METRICS["/metrics (Prometheus)"]
        HEALTH["/health & /model-info"]
    end

    subgraph Pipeline ["ML & Calibration Pipeline"]
        INGEST["Data Ingest & Temporal Split"]
        FEAT["Leakage-Safe Expanding Historical Stats"]
        MODELS["Baseline Suite (LR, RF, HistGB) -> XGBoost & LightGBM"]
        OPTUNA["Optuna Hyperparameter Tuning"]
        CALIB["Platt/Sigmoid & Isotonic Probability Calibration"]
        SHAP_EXP["TreeSHAP Explainability Engine"]
    end

    subgraph Optimizer ["Constrained Campaign Optimizer"]
        KNAPSACK["Greedy Expected Value Knapsack Allocator"]
        EV_CALC["E[V] = P(Click) × P(Conv|Click) × Margin"]
    end

    subgraph MLOps ["MLOps & Monitoring"]
        MLFLOW["MLflow Experiment & Artifact Tracking"]
        PROM["Prometheus Telemetry Scraper"]
        GRAF["Grafana Dashboards"]
        DRIFT["KS-Test & PSI Drift Monitor"]
        RETRAIN["Challenger-vs-Production Retraining Gate"]
        DB[(Supabase PostgreSQL / SQLite)]
    end

    UI --> API_REQ
    API_REQ --> Serving
    Serving --> Pipeline
    Serving --> Optimizer
    Serving --> MLOps
    Pipeline --> CALIB --> Serving
    Serving --> DB
    METRICS --> PROM --> GRAF
```

---

## 🚀 Key Features

1. **Dual-Stage Funnel ML Modeling**:
   - **CTR Model**: Estimates impression-to-click probability $P(\text{click} \mid X)$.
   - **CVR Model**: Trained strictly on clicked events to estimate post-click conversion probability $P(\text{conversion} \mid \text{click}, X)$.
   - **Leakage-Safe Feature Store**: Expanding historical stats computed strictly over prior chronological events to prevent temporal leakage.
2. **Probability Calibration**:
   - Compares Uncalibrated, Platt / Sigmoid, and Isotonic calibration.
   - Evaluates Expected Calibration Error (ECE) and Brier Score, ensuring true calibrated probabilities for downstream financial decision-making.
3. **Constrained Campaign Budget Optimizer**:
   - Formulates impression selection as a knapsack problem maximizing total Expected Value:
     $$\mathbb{E}[\text{Value}] = P(\text{click}) \times P(\text{conversion} \mid \text{click}) \times \text{Margin}$$
   - Delivers **+74.6% higher realized revenue** and **+96.3% higher expected ROI** compared to random allocation under the same budget constraint.
4. **Comprehensive Explainability**:
   - Global TreeSHAP feature attribution rankings.
   - Real-time local waterfall explanations for individual prediction requests.
5. **Production MLOps & Telemetry**:
   - **MLflow**: Tracks hyperparameter trials, metrics, and models.
   - **Prometheus & Grafana**: Live p50/p95 latency histograms, request throughput, and CTR/CVR distribution monitors.
   - **Drift Detection**: Population Stability Index (PSI) and Kolmogorov-Smirnov test tracking data and prediction shifts.
   - **Automated Challenger Retraining Gate**: Strict acceptance criteria before challenger promotion.
6. **Modern Vanilla Frontend**:
   - Dark-mode single page application built with HTML5, CSS3, and ES6 JavaScript (zero heavy framework overhead).
   - Configurable backend URL with instant status pinging.

---

## 📂 Repository Structure

```
.
├── configs/                   # Configuration files
│   ├── data.yaml              # Schema, paths, and target definitions
│   ├── features.yaml          # Categorical, numerical, and engineered feature lists
│   ├── model.yaml             # Hyperparameters, Optuna search spaces, calibration rules
│   ├── optimization.yaml      # Budget constraints, default margins, strategy settings
│   ├── monitoring.yaml        # Drift thresholds (PSI/KS) and latency SLA criteria
│   └── deployment.yaml        # Render and Cloudflare configurations
│
├── data/                      # Dataset repository
│   ├── engagement_33k_full.csv# 33,000 chronological event records
│   ├── train.csv              # 23,100 training rows
│   ├── validation.csv         # 4,950 validation rows
│   ├── test.csv               # 4,950 untouched test rows
│   └── processed/             # Engineered Parquet feature stores
│
├── database/                  # Database scripts
│   ├── schema.sql             # Supabase PostgreSQL schema
│   └── seed.sql               # Seed data for model registry
│
├── frontend/                  # Vanilla UI
│   ├── index.html             # Main dashboard UI
│   ├── css/styles.css         # Modern dark-mode styling
│   └── js/
│       ├── api.js             # API client with fallback simulation
│       ├── charts.js          # Chart.js visualization engine
│       └── dashboard.js       # UI state management & event handlers
│
├── models/                    # Model packages
│   ├── ctr/ (production & challenger)
│   └── cvr/ (production & challenger)
│
├── monitoring/                # Observability setup
│   ├── prometheus.yml         # Prometheus scrape configuration
│   └── grafana/               # Grafana dashboards & provisioning
│
├── notebooks/                 # Exploratory data analysis
│   └── 01_eda.ipynb           # EDA notebook
│
├── reports/                   # Generated evaluation artifacts
│   ├── figures/               # ROC, PR, calibration, and SHAP plots
│   ├── metrics/               # Evaluation summary JSONs
│   └── optimization/          # Optimizer benchmark comparisons
│
├── scripts/                   # Automated pipeline scripts
│   ├── download_data.py       # Data integrity validation
│   ├── prepare_data.py        # Feature engineering pipeline
│   ├── train_ctr.py           # CTR training & calibration
│   ├── train_cvr.py           # CVR training & calibration
│   ├── evaluate_models.py     # Final test set evaluation & SHAP
│   ├── run_optimization.py    # Campaign budget optimizer benchmark
│   ├── simulate_drift.py      # PSI & KS-test drift simulation
│   └── retrain.py             # Challenger retraining & promotion gate
│
├── src/engagement/            # Core library
│   ├── api/                   # FastAPI routes, schemas, and middleware
│   ├── data/                  # Ingest, validate, preprocess, split
│   ├── database/              # Client, models, repository
│   ├── evaluation/            # Metrics, plots, explainability
│   ├── features/              # Behavioral and expanding historical features
│   ├── models/                # Baselines, tune, calibrate, serialize
│   ├── monitoring/            # Drift, performance, retraining
│   ├── optimization/          # Expected value & budget knapsack
│   ├── services/              # CTR, CVR, Engagement, Optimization services
│   ├── tracking/              # MLflow tracker & model registry
│   └── utils/                 # Config, logging, paths, constants
│
├── tests/                     # Test suite
│   ├── unit/                  # Unit tests (features, metrics, calibration, optimizer)
│   ├── integration/           # Integration tests (DB, prediction flow)
│   └── api/                   # FastAPI endpoint tests
│
├── Dockerfile                 # Multi-stage production container
├── docker-compose.yml         # Local stack (API, Prometheus, Grafana)
├── params.yaml                # Global pipeline parameters
├── pytest.ini                 # Pytest configuration
├── requirements.txt           # Open-version Python dependencies
├── RESULTS.md                 # Measured test evaluation metrics
└── README.md                  # Project documentation
```

---

## ⚡ Quickstart Guide

### 1. Local Environment Setup

```bash
# Clone the repository
git clone https://github.com/your-org/realtime-engagement-optimization.git
cd realtime-engagement-optimization

# Install dependencies
pip install -r requirements.txt
```

### 2. Run End-to-End Pipeline

```bash
# 1. Prepare leakage-safe features
python scripts/prepare_data.py

# 2. Train and calibrate CTR models
python scripts/train_ctr.py

# 3. Train and calibrate CVR models
python scripts/train_cvr.py

# 4. Evaluate models on untouched test set
python scripts/evaluate_models.py

# 5. Run campaign budget optimizer benchmark
python scripts/run_optimization.py

# 6. Simulate feature/prediction drift
python scripts/simulate_drift.py

# 7. Test automated challenger retraining
python scripts/retrain.py
```

### 3. Run Test Suite

```bash
python tests/run_all_tests.py
```

### 4. Start Local FastAPI Backend

**Option A** — Run the launcher script:
```cmd
start_api.bat
```

**Option B** — Run directly:
```cmd
python -m uvicorn src.engagement.api.main:app --host 0.0.0.0 --port 8000 --reload
```
Interactive API documentation will be accessible at `http://localhost:8000/docs`.

### 5. Launch Frontend UI

**Option A** — Run the launcher script:
```cmd
start_frontend.bat
```

**Option B** — Run directly:
```cmd
python -m http.server 3000 --directory frontend
```
Navigate to `http://localhost:3000` (or open `frontend/index.html` directly in your browser).

---

## 🐳 Docker & Docker Compose Setup

Run the complete containerized stack (FastAPI Backend + Prometheus + Grafana):

```bash
docker-compose up --build
```

- **FastAPI Backend**: `http://localhost:8000`
- **Prometheus Telemetry**: `http://localhost:9090`
- **Grafana Dashboards**: `http://localhost:3000` (User: `admin`, Pass: `admin`)

---

## 📊 Summary of Measured Results

| Metric | CTR Model (Test Set) | CVR Model (Test Set) |
|---|---|---|
| **ROC-AUC** | 0.6083 | 0.5998 |
| **PR-AUC** | 0.1924 | 0.1963 |
| **Brier Score** | 0.1141 | 0.1203 |
| **Expected Calibration Error (ECE)** | 0.0089 (0.89%) | 0.0471 (4.71%) |
| **p95 Latency** | 28.88 ms | 14.12 ms |

### Campaign Optimizer Performance ($25 Budget Constraint)
- **Random Allocation**: Realized Revenue = **$2,558.69** | Expected ROI = **37.7%**
- **CTR-Only Ranking**: Realized Revenue = **$3,957.45** | Expected ROI = **59.1%**
- **Calibrated Expected Value**: Realized Revenue = **$4,466.47** (**+74.6% boost**) | Expected ROI = **74.0%** (**+96.3% boost**)

---

## 🌐 Cloud Deployment Guide

### Backend on Render Free
1. Connect your repository to **Render**.
2. Select **Web Service** and choose **Docker** or Python environment.
3. Configure start command: `uvicorn src.engagement.api.main:app --host 0.0.0.0 --port $PORT`.
4. Set environment variables from `.env.example` (including Supabase credentials).

### Frontend on Cloudflare Pages
1. In Cloudflare dashboard, create a new **Pages** project connected to your Git repository.
2. Build command: None.
3. Build output directory: `frontend`.
4. Update the API Base URL input in the UI to point to your live Render endpoint.

---

## 📄 License
MIT License.
