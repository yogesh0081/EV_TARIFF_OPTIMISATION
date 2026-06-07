"""Phase 6: Rule-based dynamic tariff recommendation engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
from src.config import load_config


class RuleBasedPricingEngine:
    """
    Rule-based tariff engine.

    Rules:
    - utilization > 80%  → increase tariff
    - utilization < 30%  → decrease tariff
    - congestion high    → surge pricing
    - demand low         → discount pricing
    """

    def __init__(self, config: dict | None = None):
        cfg = load_config()
        self.cfg = config or cfg["pricing"]
        self.base = self.cfg["base_tariff"]
        self.min_p = self.cfg["min_tariff"]
        self.max_p = self.cfg["max_tariff"]

    def recommend(self, row: pd.Series) -> float:
        price = self.base

        util = row.get("utilization_rate", row.get("occ_utilization", 0.5))
        congestion = row.get("congestion_score", 0)
        demand = row.get("demand", 0)
        demand_pctile = row.get("demand_pctile", 0.5)

        if util > self.cfg["high_utilization_threshold"]:
            price *= 1.20
        elif util < self.cfg["low_utilization_threshold"]:
            price *= self.cfg["discount_multiplier"]

        if congestion > self.cfg["congestion_threshold"]:
            price *= self.cfg["surge_multiplier"]

        if demand_pctile < 0.25:
            price *= 0.90

        if row.get("is_peak_hour", 0):
            price *= 1.10

        if row.get("is_cbd", 0):
            price *= 1.05

        return float(np.clip(price, self.min_p, self.max_p))

    def recommend_batch(self, df: pd.DataFrame) -> pd.Series:
        df = df.copy()
        df["demand_pctile"] = df.groupby("timestamp")["demand"].rank(pct=True)
        return df.apply(self.recommend, axis=1)


def apply_rule_based_pricing(df: pd.DataFrame) -> pd.DataFrame:
    """Apply rule engine to full panel."""
    engine = RuleBasedPricingEngine()
    out = df.copy()
    out["recommended_tariff"] = engine.recommend_batch(out)
    out["tariff_change_pct"] = (
        (out["recommended_tariff"] - out["price_cny_kwh"]) /
        out["price_cny_kwh"].replace(0, np.nan) * 100
    ).fillna(0)
    return out
