"""Phase 6: Optimization-based dynamic tariff engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from src.config import load_config


class OptimizationPricingEngine:
    """
    Revenue maximization subject to utilization and congestion constraints.

    max  Revenue = price × demand(price)
    s.t. utilization ∈ [0.3, 0.85]
         congestion_score ≤ 0.85
    """

    def __init__(self, config: dict | None = None):
        cfg = load_config()
        self.cfg = config or cfg["pricing"]
        self.base = self.cfg["base_tariff"]
        self.min_p = self.cfg["min_tariff"]
        self.max_p = self.cfg["max_tariff"]
        self.elasticity = -0.3  # assumed price elasticity of demand

    def _demand_at_price(self, base_demand: float, base_price: float, price: float) -> float:
        """Constant elasticity demand function."""
        if base_price <= 0:
            return base_demand
        ratio = price / base_price
        return base_demand * (ratio ** self.elasticity)

    def optimize_price(self, row: pd.Series) -> float:
        base_demand = max(row.get("demand", 1), 0.01)
        current_price = max(row.get("price_cny_kwh", self.base), 0.01)
        util = row.get("utilization_rate", 0.5)
        congestion = row.get("congestion_score", 0)

        def neg_revenue(p):
            p = p[0]
            d = self._demand_at_price(base_demand, current_price, p)
            return -(p * d)

        def util_constraint(p):
            d = self._demand_at_price(base_demand, current_price, p[0])
            new_util = util * (d / base_demand)
            return 0.85 - new_util  # util ≤ 0.85

        def util_lower(p):
            d = self._demand_at_price(base_demand, current_price, p[0])
            new_util = util * (d / base_demand)
            return new_util - 0.30  # util ≥ 0.30

        constraints = [
            {"type": "ineq", "fun": util_constraint},
            {"type": "ineq", "fun": util_lower},
        ]

        # Surge if congested
        x0 = [self.base * 1.2 if congestion > 0.85 else current_price]
        result = minimize(
            neg_revenue, x0, method="SLSQP",
            bounds=[(self.min_p, self.max_p)],
            constraints=constraints,
            options={"maxiter": 100},
        )
        return float(np.clip(result.x[0], self.min_p, self.max_p))

    def optimize_batch(self, df: pd.DataFrame, sample_size: int = 5000) -> pd.DataFrame:
        """Optimize tariffs for a sample of rows (full grid is expensive)."""
        out = df.copy()
        if len(out) > sample_size:
            sample_idx = out.sample(sample_size, random_state=42).index
        else:
            sample_idx = out.index

        out["optimized_tariff"] = out["price_cny_kwh"]
        for idx in sample_idx:
            out.loc[idx, "optimized_tariff"] = self.optimize_price(out.loc[idx])

        # Fill remaining with rule-based fallback
        from src.pricing.rule_engine import RuleBasedPricingEngine
        rule_engine = RuleBasedPricingEngine()
        mask = out["optimized_tariff"] == out["price_cny_kwh"]
        if mask.any():
            out.loc[mask, "optimized_tariff"] = rule_engine.recommend_batch(out[mask])

        out["optimized_revenue"] = out["optimized_tariff"] * out["demand"]
        return out


def apply_optimization_pricing(df: pd.DataFrame) -> pd.DataFrame:
    engine = OptimizationPricingEngine()
    return engine.optimize_batch(df)
