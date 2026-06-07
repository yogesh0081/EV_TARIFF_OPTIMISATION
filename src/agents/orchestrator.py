"""Phase 7: Agentic AI Architecture — three specialized agents."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from src.config import load_config
from src.pricing.rule_engine import RuleBasedPricingEngine
from src.pricing.optimizer import OptimizationPricingEngine


class DemandPredictionAgent:
    """
    Agent 1: Demand Prediction Agent
    Input:  Historical demand, utilization, occupancy
    Output: Forecasts for demand, utilization, load, congestion
    """

    name = "DemandPredictionAgent"

    def __init__(self):
        cfg = load_config()
        self.models_dir = Path(cfg["paths"]["models_dir"])
        self.models = {}
        for target in ["demand", "utilization", "charging_load", "congestion_probability"]:
            for prefix in ["xgb", "rf", "lgb", "cb"]:
                path = self.models_dir / f"{prefix}_{target}.joblib"
                if path.exists():
                    self.models[target] = joblib.load(path)
                    break

    def predict(self, features: pd.DataFrame) -> dict:
        forecasts = {}
        for target, model in self.models.items():
            from src.models.forecasting import FEATURE_COLS
            avail = [c for c in FEATURE_COLS if c in features.columns]
            X = features[avail].fillna(0)
            forecasts[target] = model.predict(X)
        return forecasts

    def run(self, panel: pd.DataFrame) -> pd.DataFrame:
        print(f"[{self.name}] Generating forecasts...")
        out = panel.copy()
        if not self.models:
            # Fallback: use lag-based forecast
            out["forecast_demand"] = out.groupby("grid_id")["demand"].shift(-1).fillna(out["demand"])
            out["forecast_utilization"] = out.groupby("grid_id")["utilization_rate"].shift(-1).fillna(out["utilization_rate"])
            out["forecast_congestion"] = (out["forecast_utilization"] > 0.85).astype(float)
            return out

        forecasts = self.predict(out)
        for key, vals in forecasts.items():
            out[f"forecast_{key}"] = vals
        return out


class TariffPricingAgent:
    """
    Agent 2: Tariff Pricing Agent
    Input:  Forecasts from Demand Agent
    Output: Dynamic tariff recommendations per station per hour
    """

    name = "TariffPricingAgent"

    def __init__(self, mode: str = "hybrid"):
        self.mode = mode  # "rule", "optimization", "hybrid"
        self.rule_engine = RuleBasedPricingEngine()
        self.opt_engine = OptimizationPricingEngine()

    def run(self, panel: pd.DataFrame) -> pd.DataFrame:
        print(f"[{self.name}] Computing dynamic tariffs (mode={self.mode})...")
        out = panel.copy()

        if self.mode in ("rule", "hybrid"):
            out["dynamic_tariff"] = self.rule_engine.recommend_batch(out)

        if self.mode in ("optimization", "hybrid"):
            opt = self.opt_engine.optimize_batch(out, sample_size=min(3000, len(out)))
            if self.mode == "hybrid":
                out["dynamic_tariff"] = 0.6 * out["dynamic_tariff"] + 0.4 * opt["optimized_tariff"]
            else:
                out["dynamic_tariff"] = opt["optimized_tariff"]

        out["projected_revenue"] = out["dynamic_tariff"] * out["demand"]
        return out


class MonitoringLearningAgent:
    """
    Agent 3: Monitoring & Learning Agent
    Input:  Actual outcomes vs predictions
    Output: Feedback, KPI tracking, model drift alerts
    """

    name = "MonitoringLearningAgent"

    def run(self, panel: pd.DataFrame, predictions: pd.DataFrame | None = None) -> dict:
        print(f"[{self.name}] Evaluating outcomes and generating feedback...")
        feedback = {
            "timestamp": datetime.now().isoformat(),
            "kpis": {},
            "alerts": [],
            "recommendations": [],
        }

        # Revenue KPIs
        baseline_revenue = (panel["price_cny_kwh"] * panel["demand"]).sum()
        if "dynamic_tariff" in panel.columns:
            new_revenue = (panel["dynamic_tariff"] * panel["demand"]).sum()
            gain_pct = (new_revenue - baseline_revenue) / baseline_revenue * 100
            feedback["kpis"]["revenue_gain_pct"] = round(gain_pct, 2)
            feedback["kpis"]["baseline_revenue"] = round(baseline_revenue, 2)
            feedback["kpis"]["dynamic_revenue"] = round(new_revenue, 2)

        feedback["kpis"]["avg_utilization"] = round(panel["utilization_rate"].mean(), 4)
        feedback["kpis"]["avg_congestion_score"] = round(panel["congestion_score"].mean(), 4)
        feedback["kpis"]["avg_waiting_time_proxy"] = round(panel["waiting_time_proxy"].mean(), 2)
        feedback["kpis"]["pct_overloaded_grids"] = round(
            (panel.groupby("grid_id")["utilization_rate"].mean() > 0.8).mean() * 100, 1
        )
        feedback["kpis"]["pct_underutilized_grids"] = round(
            (panel.groupby("grid_id")["utilization_rate"].mean() < 0.3).mean() * 100, 1
        )

        # Prediction vs reality
        if predictions is not None and "forecast_demand" in predictions.columns:
            actual = panel["demand"].values
            predicted = predictions["forecast_demand"].values[:len(actual)]
            mae = np.mean(np.abs(actual - predicted))
            feedback["kpis"]["forecast_mae"] = round(float(mae), 4)
            if mae > panel["demand"].std():
                feedback["alerts"].append("HIGH_FORECAST_ERROR: Consider retraining demand models")

        if feedback["kpis"].get("avg_utilization", 0) > 0.85:
            feedback["alerts"].append("HIGH_UTILIZATION: Increase surge pricing thresholds")
        if feedback["kpis"].get("pct_underutilized_grids", 0) > 40:
            feedback["recommendations"].append("Apply aggressive off-peak discounts to underutilized grids")

        return feedback


class AgentOrchestrator:
    """Coordinates the three-agent workflow."""

    def __init__(self):
        self.demand_agent = DemandPredictionAgent()
        self.pricing_agent = TariffPricingAgent(mode="hybrid")
        self.monitoring_agent = MonitoringLearningAgent()

    def execute(self, panel: pd.DataFrame) -> tuple:
        print("\n=== Agentic AI Workflow ===")
        # Step 1: Forecast
        forecasted = self.demand_agent.run(panel)
        # Step 2: Price
        priced = self.pricing_agent.run(forecasted)
        # Step 3: Monitor & Learn
        feedback = self.monitoring_agent.run(priced, forecasted)

        cfg = load_config()
        report_dir = Path(cfg["paths"]["reports_dir"])
        with open(report_dir / "agent_feedback.json", "w") as f:
            json.dump(feedback, f, indent=2)

        return priced, feedback
