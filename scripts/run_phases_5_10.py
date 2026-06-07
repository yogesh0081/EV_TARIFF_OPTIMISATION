#!/usr/bin/env python3
"""Run phases 5-10 on preprocessed data (resume pipeline)."""

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from src.config import load_config
from src.models.forecasting import train_all_models
from src.agents.orchestrator import AgentOrchestrator
from src.simulation.engine import SimulationEngine
from src.monitoring.dashboard import generate_dashboard_html, compute_kpis
from src.insights.business import generate_business_insights
import json


def main():
    cfg = load_config()
    start = time.time()

    print("Loading featured panel...")
    featured = pd.read_parquet(f"{cfg['paths']['processed_dir']}/featured_panel.parquet")
    print(f"Loaded {len(featured):,} rows")

    with open(f"{cfg['paths']['reports_dir']}/eda_insights.json") as f:
        eda_insights = json.load(f)

    # Phase 5
    print("\n[PHASE 5] Demand Forecasting...")
    model_results = train_all_models(featured)

    # Phase 6-7: Sample for agent workflow
    print("\n[PHASE 6-7] Agentic AI Framework...")
    agent_sample = featured.sample(min(100000, len(featured)), random_state=42)
    orchestrator = AgentOrchestrator()
    priced_panel, agent_feedback = orchestrator.execute(agent_sample)

    # Phase 8
    print("\n[PHASE 8] Monitoring...")
    kpis = compute_kpis(priced_panel)
    generate_dashboard_html(priced_panel)

    # Phase 9
    print("\n[PHASE 9] Simulation...")
    sim_sample = featured.sample(min(500000, len(featured)), random_state=42)
    simulator = SimulationEngine()
    simulation = simulator.compare(sim_sample)

    # Phase 10
    print("\n[PHASE 10] Business Insights...")
    business = generate_business_insights(featured, eda_insights, simulation)

    print(f"\nDone in {time.time()-start:.1f}s")
    print(f"Revenue Gain: {simulation.get('revenue_gain_pct', 0):.1f}%")


if __name__ == "__main__":
    main()
