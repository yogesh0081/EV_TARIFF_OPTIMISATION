#!/usr/bin/env python3
"""
EV Tariff Optimisation — End-to-End Pipeline
Runs all 11 phases of the analytics project.
"""

import sys
import time
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.inspector import run_full_inspection
from src.data.cleaner import run_preprocessing
from src.features.engineering import engineer_all_features
from src.eda.analysis import run_eda
from src.models.forecasting import train_all_models
from src.agents.orchestrator import AgentOrchestrator
from src.simulation.engine import SimulationEngine
from src.monitoring.dashboard import generate_dashboard_html, compute_kpis
from src.insights.business import generate_business_insights
from src.config import load_config


def main():
    start = time.time()
    cfg = load_config()
    print("=" * 60)
    print("EV TARIFF OPTIMISATION — FULL PIPELINE")
    print("=" * 60)

    # Phase 1: Data Understanding
    print("\n[PHASE 1] Data Understanding...")
    inspection = run_full_inspection()

    # Phase 2: Preprocessing
    print("\n[PHASE 2] Data Preprocessing...")
    panel, acn, raw_datasets = run_preprocessing(save=True)

    # Phase 3: Feature Engineering
    print("\n[PHASE 3] Feature Engineering...")
    info_df = raw_datasets["information"]
    distance_df = raw_datasets.get("distance")
    featured = engineer_all_features(panel, info_df, distance_df)
    featured.to_parquet(f"{cfg['paths']['processed_dir']}/featured_panel.parquet", index=False)

    # Phase 4: EDA
    print("\n[PHASE 4] Exploratory Data Analysis...")
    eda_insights = run_eda(featured)

    # Phase 5: Demand Forecasting
    print("\n[PHASE 5] Demand Forecasting...")
    model_results = train_all_models(featured)

    # Phase 6 & 7: Agentic AI (Pricing + Orchestration)
    print("\n[PHASE 6-7] Agentic AI Framework...")
    orchestrator = AgentOrchestrator()
    priced_panel, agent_feedback = orchestrator.execute(featured)

    # Phase 8: Monitoring
    print("\n[PHASE 8] Monitoring System...")
    kpis = compute_kpis(priced_panel)
    generate_dashboard_html(priced_panel)

    # Phase 9: Simulation
    print("\n[PHASE 9] Simulation Engine...")
    simulator = SimulationEngine()
    simulation = simulator.compare(featured)

    # Phase 10: Business Insights
    print("\n[PHASE 10] Business Insights...")
    business = generate_business_insights(featured, eda_insights, simulation)

    elapsed = time.time() - start
    print("\n" + "=" * 60)
    print(f"PIPELINE COMPLETE in {elapsed:.1f}s")
    print("=" * 60)
    print(f"\nRevenue Gain: {simulation.get('revenue_gain_pct', 0):.1f}%")
    print(f"Reports: {cfg['paths']['reports_dir']}")
    print(f"Figures: {cfg['paths']['figures_dir']}")
    print(f"Models:  {cfg['paths']['models_dir']}")

    return {
        "inspection": inspection,
        "eda": eda_insights,
        "models": model_results,
        "simulation": simulation,
        "business": business,
        "kpis": kpis,
    }


if __name__ == "__main__":
    main()
