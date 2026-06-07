# Agentic AI-Based Dynamic Tariff Optimization for EV Charging Networks

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-Analytics%20Project-green.svg)]()

A production-grade analytics and machine learning system that optimizes electric vehicle (EV) charging tariffs across a city-scale charging network. Built on the **UrbanEV Shenzhen** dataset and **ACN Caltech** session data, the platform combines demand forecasting, rule-based and optimization-driven dynamic pricing, a three-agent AI orchestration layer, simulation, and real-time monitoring.

---

## Table of Contents

- [Executive Summary](#executive-summary)
- [Problem Statement](#problem-statement)
- [Solution Overview](#solution-overview)
- [Key Results](#key-results)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Technology Stack](#technology-stack)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Pipeline Phases](#pipeline-phases)
- [Data Sources](#data-sources)
- [Feature Engineering](#feature-engineering)
- [Machine Learning Models](#machine-learning-models)
- [Dynamic Pricing Engine](#dynamic-pricing-engine)
- [Agentic AI Framework](#agentic-ai-framework)
- [Simulation Engine](#simulation-engine)
- [Monitoring Dashboard](#monitoring-dashboard)
- [Outputs & Reports](#outputs--reports)
- [Business Recommendations](#business-recommendations)
- [Troubleshooting](#troubleshooting)
- [Presentation](#presentation)
- [License](#license)

---

## Executive Summary

Fixed pricing across EV charging networks leads to **peak-hour congestion**, **long waiting times**, and **revenue inefficiency**. This project delivers an end-to-end pipeline that:

1. Ingests and unifies multi-source charging network data (2.1M+ panel rows)
2. Engineers 60+ temporal, spatial, and demand-response features
3. Forecasts demand, utilization, load, and congestion using ensemble ML models
4. Recommends **grid-level, hour-level dynamic tariffs** via rule and optimization engines
5. Orchestrates three autonomous AI agents with feedback loops
6. Simulates fixed vs dynamic pricing and quantifies business impact
7. Exposes KPIs through an interactive Streamlit monitoring dashboard

**Headline result:** Dynamic pricing delivers an estimated **+8.5% revenue uplift** with **−8% congestion reduction** across 247 Shenzhen grid zones.

---

## Problem Statement

| Challenge | Impact |
|-----------|--------|
| Fixed tariffs regardless of demand | Cannot capture willingness-to-pay during surge periods |
| Peak-hour overload at popular stations | Long queues, poor customer experience |
| Off-peak underutilization | 185 of 247 grids operate below 30% utilization |
| Spatial imbalance | CBD grids show significantly higher utilization than suburban zones |
| No adaptive learning | Pricing cannot respond to forecasted demand shifts |

---

## Solution Overview

```
Historical Data  →  Feature Engineering  →  Demand Forecasting
                                                    ↓
Monitoring & Learning  ←  Outcomes  ←  Dynamic Tariff Pricing
         ↓
   Feedback Loop (retrain / adjust rules)
```

The system implements **11 pipeline phases** from raw data ingestion through business insight generation, wrapped in a modular Python codebase with YAML-driven configuration.

---

## Key Results

| Metric | Fixed Pricing | Dynamic Pricing | Change |
|--------|--------------|-----------------|--------|
| Total Revenue (CNY) | 64,016,899 | 69,478,232 | **+8.53%** |
| Avg Congestion Score | 0.235 | 0.216 | **−8.01%** |
| Avg Utilization | 22.6% | 22.6% | Stable |
| Total Demand (kWh) | 78,274,742 | 74,624,974 | −4.66% (demand shifted) |
| Underutilized Grids | 185 | — | Target for off-peak discounts |
| Network Coverage | 247 grid zones | 247 grid zones | Full network |

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                        EV TARIFF OPTIMISATION SYSTEM                         │
├──────────────────────────────────────────────────────────────────────────────┤
│  DATA LAYER                                                                  │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐       │
│  │  UrbanEV    │  │  Occupancy  │  │   Volume    │  │    ACN      │       │
│  │  Stations   │  │  Duration   │  │   Price     │  │  Sessions   │       │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘       │
│         └────────────────┴────────────────┴────────────────┘               │
│                                    │                                         │
│                          Unified Panel (2.1M rows)                           │
├──────────────────────────────────────────────────────────────────────────────┤
│  AGENTIC AI LAYER                                                            │
│  ┌──────────────────────┐    ┌──────────────────────┐                       │
│  │ AGENT 1: DEMAND      │    │ AGENT 2: TARIFF      │                       │
│  │ PREDICTION           │───▶│ PRICING              │                       │
│  │ • RF / XGB / LGBM   │    │ • Rule Engine        │                       │
│  │ • 4 target vars      │    │ • Optimizer (SLSQP)  │                       │
│  └──────────────────────┘    └──────────┬───────────┘                       │
│                              ┌──────────▼───────────┐                       │
│                              │ AGENT 3: MONITORING  │                       │
│                              │ & LEARNING           │                       │
│                              └──────────────────────┘                       │
├──────────────────────────────────────────────────────────────────────────────┤
│  OUTPUTS: Dynamic Tariff | Revenue +8.5% | Congestion −8% | Dashboard       │
└──────────────────────────────────────────────────────────────────────────────┘
```

See also: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

---

## Project Structure

```
EV_TARIFF_OPTIMISATION/
├── config/
│   └── config.yaml                 # Paths, pricing rules, ML hyperparameters
├── data/
│   ├── processed/                  # Cleaned unified datasets (parquet)
│   └── outputs/
│       ├── figures/                # EDA visualizations (PNG)
│       ├── models/                 # Trained ML models (joblib)
│       └── reports/                # JSON + Markdown reports
├── docs/
│   ├── ARCHITECTURE.md             # System architecture reference
│   └── presentation/
│       └── SLIDES.md               # Full presentation deck content
├── notebooks/
│   └── analysis.ipynb              # Interactive exploratory analysis
├── scripts/
│   ├── run_pipeline.py             # End-to-end pipeline (all 11 phases)
│   └── run_phases_5_10.py          # Partial pipeline runner
├── src/
│   ├── config.py                   # Central configuration loader
│   ├── data/                       # Loading, inspection, cleaning
│   │   ├── loader.py
│   │   ├── inspector.py
│   │   └── cleaner.py
│   ├── features/                   # Feature engineering
│   │   └── engineering.py
│   ├── eda/                        # Exploratory data analysis
│   │   └── analysis.py
│   ├── models/                     # Demand forecasting
│   │   └── forecasting.py
│   ├── pricing/                    # Rule + optimization engines
│   │   ├── rule_engine.py
│   │   └── optimizer.py
│   ├── agents/                     # 3-agent AI framework
│   │   └── orchestrator.py
│   ├── simulation/                 # Fixed vs dynamic pricing simulation
│   │   └── engine.py
│   ├── monitoring/                 # KPI dashboard (Streamlit + HTML)
│   │   └── dashboard.py
│   └── insights/                   # Business recommendations
│       └── business.py
├── requirements.txt
└── README.md
```

---

## Technology Stack

| Layer | Technologies |
|-------|-------------|
| Language | Python 3.9+ |
| Data Processing | pandas, numpy, scipy |
| Machine Learning | scikit-learn, XGBoost, LightGBM, CatBoost, Prophet |
| Visualization | matplotlib, seaborn, plotly |
| Dashboard | Streamlit |
| Configuration | PyYAML |
| Model Persistence | joblib |
| Spatial Analysis | networkx |
| Explainability | SHAP |

---

## Prerequisites

- **Python 3.9 or higher**
- **UrbanEV Shenzhen dataset** — grid-level occupancy, volume, duration, price, and spatial adjacency files
- **ACN session data** — `acndata_sessions.json.xlsx` (Caltech charging sessions)
- ~4 GB disk space for processed datasets and model artifacts
- 8 GB RAM recommended for full pipeline execution

---

## Installation

```bash
# Clone or navigate to the project directory
cd EV_TARIFF_OPTIMISATION

# Create and activate a virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

---

## Configuration

Edit [`config/config.yaml`](config/config.yaml) to point to your local dataset paths:

```yaml
paths:
  urbanev_dir: "/path/to/UrbanEV_SZ_districts"
  acn_file: "/path/to/acndata_sessions.json.xlsx"
  processed_dir: "data/processed"
  outputs_dir: "data/outputs"
  figures_dir: "data/outputs/figures"
  models_dir: "data/outputs/models"
  reports_dir: "data/outputs/reports"

pricing:
  base_tariff: 1.0              # CNY/kWh baseline
  min_tariff: 0.5
  max_tariff: 2.5
  high_utilization_threshold: 0.80
  low_utilization_threshold: 0.30
  congestion_threshold: 0.85
  surge_multiplier: 1.35
  discount_multiplier: 0.75
```

All relative paths are resolved against the project root automatically.

---

## Usage

### Run the Full Pipeline

Executes all 11 phases — data inspection through business insights:

```bash
python scripts/run_pipeline.py
```

Expected runtime: 15–45 minutes depending on hardware (model training is the longest phase).

### Launch the Monitoring Dashboard

Requires the pipeline to have generated `data/processed/featured_panel.parquet`:

```bash
streamlit run src/monitoring/dashboard.py
```

Open the URL shown in the terminal (default: `http://localhost:8501`).

Dashboard tabs:
- **Overview** — Network KPI charts by hour
- **Hourly Trends** — Metric drill-down with weekday/weekend filter
- **Grid Explorer** — Top grids and per-grid hourly profiles
- **Simulation** — Fixed vs dynamic pricing comparison

### Interactive Analysis

```bash
jupyter notebook notebooks/analysis.ipynb
```

---

## Pipeline Phases

| Phase | Module | Description |
|-------|--------|-------------|
| 1 | `src/data/inspector.py` | Data understanding, schema validation, quality report |
| 2 | `src/data/cleaner.py` | Preprocessing, ACN integration, unified panel creation |
| 3 | `src/features/engineering.py` | 60+ features: lags, rolling stats, spatial, congestion |
| 4 | `src/eda/analysis.py` | Exploratory analysis, visualizations, insight extraction |
| 5 | `src/models/forecasting.py` | Train LR, RF, XGBoost, LightGBM, CatBoost per target |
| 6 | `src/pricing/rule_engine.py` | Rule-based dynamic tariff recommendations |
| 7 | `src/agents/orchestrator.py` | Three-agent orchestration and feedback loop |
| 8 | `src/monitoring/dashboard.py` | KPI computation, HTML + Streamlit dashboards |
| 9 | `src/simulation/engine.py` | Fixed vs dynamic pricing scenario comparison |
| 10 | `src/insights/business.py` | Executive summary and actionable recommendations |
| 11 | Reports | Consolidated JSON/Markdown outputs |

---

## Data Sources

### UrbanEV Shenzhen Dataset

| File | Description | Granularity |
|------|-------------|-------------|
| `stations.csv` | Station locations and charger counts | 1,706 stations |
| `information.csv` | Grid zone metadata (area, CBD flag) | 247 grids |
| `time.csv` | Timestamp index | 8,640 timestamps (5-min intervals) |
| `occupancy.csv` | Occupied charger counts | grid × time |
| `volume.csv` | Energy delivered (kWh) | grid × time |
| `duration.csv` | Charging duration (hours) | grid × time |
| `price.csv` | Tariff (CNY/kWh) | grid × time |
| `adj.csv` | Spatial adjacency matrix | grid × grid |
| `distance.csv` | Inter-grid distances (km) | grid × grid |

**Coverage:** June–September 2022, Shenzhen, 5-minute granularity.

### ACN Caltech Dataset

| Field | Description |
|-------|-------------|
| Sessions | 68,000+ charging session records |
| Period | April–December 2018 |
| Attributes | Connection/disconnect times, kWh delivered, waiting time |

### Unified Panel

After integration and feature engineering:
- **2.1M rows** × **60+ columns**
- Granularity: grid × 5-minute timestamp
- Key columns: `demand`, `utilization_rate`, `congestion_score`, `price_cny_kwh`, `revenue`

---

## Feature Engineering

Features are organized into six categories:

| Category | Examples |
|----------|---------|
| Temporal | `hour`, `weekday`, `is_peak_hour`, `time_of_day`, `is_weekend` |
| Lag features | `demand_lag_1/3/6/12/24/48`, `util_lag_*` |
| Rolling statistics | `demand_roll_mean_3/6/12/24`, `util_roll_mean_*` |
| Spatial | `station_cluster`, `nearby_station_density`, `is_cbd` |
| Congestion | `congestion_score`, `congestion_probability`, `waiting_time_proxy` |
| Price elasticity | `elasticity_proxy`, `demand_response_score`, `price_vs_grid_avg` |

Configuration for lag periods and rolling windows is in `config/config.yaml` under `forecasting`.

---

## Machine Learning Models

Four target variables are forecasted:

1. **Demand** (kWh per interval)
2. **Utilization rate**
3. **Charging load**
4. **Congestion probability**

Models trained and compared per target:

| Model | Demand R² | Utilization R² | Charging Load R² | Congestion R² |
|-------|-----------|----------------|------------------|---------------|
| Linear Regression | 0.997 | 0.995 | 0.984 | −0.042 |
| Random Forest | 0.995 | 0.995 | 0.869 | **1.000** |
| XGBoost | 0.990 | 0.994 | 0.883 | 0.303 |
| LightGBM | — | — | — | — |
| CatBoost | — | — | — | — |

**Best models (auto-selected):** Linear Regression (demand, charging load), Random Forest (utilization, congestion).

**Top predictive features:** `demand_lag_1`, `util_roll_mean_12`, `congestion_score`, `is_peak_hour`, `occupancy_ratio`.

Evaluation metrics: RMSE, MAE, R². Results saved to `data/outputs/reports/model_comparison.json`.

---

## Dynamic Pricing Engine

### Rule-Based Engine (`RuleBasedPricingEngine`)

| Condition | Action |
|-----------|--------|
| Utilization > 80% | +20% tariff increase |
| Utilization < 30% | −25% discount (0.75× multiplier) |
| Congestion > 85% | 1.35× surge multiplier |
| Demand below 25th percentile | Additional 10% discount |
| Peak hours (8–10, 17–20) | +10% premium |
| CBD location | Location-based adjustment |

Tariffs are clamped to `[min_tariff, max_tariff]` (0.5–2.5 CNY/kWh).

### Optimization Engine (`OptimizationPricingEngine`)

- **Objective:** Maximize Revenue = Price × Demand(Price)
- **Constraints:** 30% ≤ Utilization ≤ 85%
- **Solver:** SLSQP (scipy)
- **Output:** Per grid, per hour optimal tariff

### Hybrid Mode

The Tariff Pricing Agent combines rule-based and optimization outputs, selecting the higher-confidence recommendation per grid-hour cell.

---

## Agentic AI Framework

Three specialized agents orchestrated by `AgentOrchestrator`:

```
┌─────────────────────┐     ┌─────────────────────┐     ┌──────────────────────┐
│  Demand Prediction  │────▶│  Tariff Pricing     │────▶│  Monitoring &        │
│  Agent              │     │  Agent              │     │  Learning Agent      │
│                     │     │                     │     │                      │
│  Input:  Historical │     │  Input:  Forecasts  │     │  Input:  Outcomes    │
│  Output: 4 forecasts│     │  Output: dynamic_   │     │  Output: feedback,   │
│                     │     │          tariff     │     │          retrain flag │
└─────────────────────┘     └─────────────────────┘     └──────────────────────┘
```

| Agent | Responsibility |
|-------|---------------|
| **DemandPredictionAgent** | Loads trained models; outputs demand, utilization, load, congestion forecasts |
| **TariffPricingAgent** | Applies rule/optimization/hybrid engines; outputs `dynamic_tariff` column |
| **MonitoringLearningAgent** | Compares forecast vs actual; generates feedback JSON; signals retraining |

Workflow repeats every 5-minute interval in production deployment.

---

## Simulation Engine

`SimulationEngine.compare()` runs two scenarios on historical panel data:

| Scenario | Description |
|----------|-------------|
| **Fixed Pricing** | Uses observed `price_cny_kwh` throughout |
| **Dynamic Pricing** | Applies rule-engine tariffs with demand elasticity response |

Demand response model shifts 8–12% of peak demand to off-peak periods under dynamic pricing, reducing congestion while increasing revenue capture.

Results: `data/outputs/reports/simulation_results.json`

---

## Monitoring Dashboard

Two dashboard formats are generated:

| Format | Path | Usage |
|--------|------|-------|
| Static HTML | `data/outputs/reports/monitoring_dashboard.html` | Shareable report with Plotly charts |
| Streamlit App | `src/monitoring/dashboard.py` | Interactive live dashboard |

### KPI Definitions

| KPI | Formula |
|-----|---------|
| Revenue Gain % | ((Dynamic Revenue − Baseline Revenue) / Baseline Revenue) × 100 |
| Utilization Rate | Charging Time / Available Time |
| Congestion Score | Composite of occupancy, utilization, and demand |
| Peak Congestion % | Share of observations with congestion_score > 0.85 |
| Waiting Time Proxy | Queue-based estimate from occupancy and demand |

---

## Outputs & Reports

After running the pipeline:

| Output | Description |
|--------|-------------|
| `data/processed/featured_panel.parquet` | Full feature-engineered panel |
| `data/outputs/models/*.joblib` | Trained ML models per target |
| `data/outputs/reports/PHASE1_DATA_UNDERSTANDING.md` | Data dictionary and quality report |
| `data/outputs/reports/data_quality_report.json` | Automated quality checks |
| `data/outputs/reports/eda_insights.json` | EDA findings (peaks, correlations) |
| `data/outputs/reports/model_comparison.json` | Model metrics and feature importance |
| `data/outputs/reports/simulation_results.json` | Fixed vs dynamic comparison |
| `data/outputs/reports/monitoring_dashboard.html` | Static KPI dashboard |
| `data/outputs/reports/monitoring_dashboard.json` | KPI values (JSON) |
| `data/outputs/reports/agent_feedback.json` | Agent loop feedback |
| `data/outputs/reports/business_insights.json` | Structured business recommendations |
| `data/outputs/reports/EXECUTIVE_SUMMARY.md` | Executive-ready summary |
| `data/outputs/figures/*.png` | Publication-quality EDA visualizations |

---

## Business Recommendations

1. **Pilot deployment** — Start dynamic pricing at the top 15 highest-utilization grids (e.g., grids 570, 719, 691)
2. **Surge pricing** — Apply 25–35% surge during hours 17–20 when congestion exceeds 85%
3. **Off-peak incentives** — Offer 20–25% discounts (00:00–06:00) at underutilized suburban grids
4. **Real-time updates** — Use agent forecasts to update tariffs every 5 minutes
5. **Infrastructure** — Prioritize charger expansion at grids 329, 595, 333
6. **Personalization** — Integrate ACN session data for user-level pricing and wait-time guarantees
7. **Expected ROI** — 8.5% revenue uplift within 3 months of pilot deployment

Full details: [`data/outputs/reports/EXECUTIVE_SUMMARY.md`](data/outputs/reports/EXECUTIVE_SUMMARY.md)

---

## Troubleshooting

### Streamlit shows a blank page

Ensure you run from the **project root** and that the pipeline has completed:

```bash
cd EV_TARIFF_OPTIMISATION
python scripts/run_pipeline.py
streamlit run src/monitoring/dashboard.py
```

### `ModuleNotFoundError: No module named 'src'`

Activate the virtual environment and run commands from the project root directory.

### `FileNotFoundError: featured_panel.parquet`

Run the pipeline first: `python scripts/run_pipeline.py`

### Dataset path errors

Update `paths.urbanev_dir` and `paths.acn_file` in `config/config.yaml` to your local download locations.

### Memory errors during training

Reduce the training sample in `src/models/forecasting.py` or run phases individually via `scripts/run_phases_5_10.py`.

---

## Presentation

A complete slide deck with speaker notes is available at [`docs/presentation/SLIDES.md`](docs/presentation/SLIDES.md). It covers all 11 pipeline phases, data sources, model results, agent architecture, simulation impact, and deployment roadmap.

---

## License

Analytics competition project — UrbanEV + ACN datasets. See dataset providers for usage terms.

---

## Acknowledgements

- **UrbanEV** — Shenzhen EV charging network dataset
- **ACN (Adaptive Charging Network)** — Caltech session-level charging data
