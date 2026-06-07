"""Phase 5: Demand forecasting with multiple ML models."""

import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from src.config import load_config

warnings.filterwarnings("ignore")

TARGETS = ["demand", "utilization_rate", "charging_load", "congestion_probability"]

FEATURE_COLS = [
    "hour", "minute", "day", "weekday", "month", "quarter",
    "is_weekend", "is_peak_hour", "occupancy", "occupancy_ratio",
    "charger_capacity", "fast_count", "slow_count", "area",
    "price_cny_kwh", "CBD", "is_cbd", "station_cluster",
    "nearby_station_density", "demand_lag_1", "demand_lag_6",
    "demand_lag_12", "demand_lag_24", "util_lag_1", "util_lag_6",
    "demand_roll_mean_6", "demand_roll_mean_12", "demand_roll_mean_24",
    "util_roll_mean_6", "util_roll_mean_12", "congestion_score",
    "free_chargers", "elasticity_proxy",
]


def _prepare_xy(df: pd.DataFrame, target: str):
    available = [c for c in FEATURE_COLS if c in df.columns]
    X = df[available].copy()
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    X = X.fillna(0)
    y = df[target].fillna(0)
    return X, y, available


def _evaluate(y_true, y_pred) -> dict:
    return {
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }


def train_all_models(df: pd.DataFrame, sample_size: int = 200000) -> dict:
    """Train and compare forecasting models for all targets."""
    cfg = load_config()
    models_dir = Path(cfg["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)

    # Sample for tractable training on large panels
    if len(df) > sample_size:
        df = df.sample(sample_size, random_state=cfg["data"]["random_seed"]).sort_index()
        print(f"  Sampled {sample_size:,} rows for model training")

    # Map target names
    target_map = {
        "demand": "demand",
        "utilization": "utilization_rate",
        "charging_load": "charging_load",
        "congestion_probability": "congestion_probability",
    }

    df = df.copy()
    df["charging_load"] = df.get("charging_load", df.get("duration_hours", 0))

    # Time-based split
    n = len(df)
    train_end = int(n * cfg["data"]["train_ratio"])
    val_end = int(n * (cfg["data"]["train_ratio"] + cfg["data"]["val_ratio"]))
    train_df = df.iloc[:train_end]
    test_df = df.iloc[val_end:]

    all_results = {}

    for target_key, target_col in target_map.items():
        if target_col not in df.columns:
            continue
        print(f"\n--- Training models for: {target_key} ---")
        X_train, y_train, feat_cols = _prepare_xy(train_df, target_col)
        X_test, y_test, _ = _prepare_xy(test_df, target_col)

        target_results = {}

        # 1. Linear Regression (baseline)
        lr = LinearRegression()
        lr.fit(X_train, y_train)
        pred = lr.predict(X_test)
        target_results["LinearRegression"] = {
            "metrics": _evaluate(y_test, pred),
            "feature_importance": dict(zip(feat_cols, np.abs(lr.coef_).tolist())),
        }

        # 2. Random Forest
        rf = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)
        rf.fit(X_train, y_train)
        pred = rf.predict(X_test)
        target_results["RandomForest"] = {
            "metrics": _evaluate(y_test, pred),
            "feature_importance": dict(zip(feat_cols, rf.feature_importances_.tolist())),
        }
        joblib.dump(rf, models_dir / f"rf_{target_key}.joblib")

        # 3. XGBoost
        try:
            import xgboost as xgb
            xgb_model = xgb.XGBRegressor(
                n_estimators=80, max_depth=6, learning_rate=0.1,
                random_state=42, n_jobs=-1, verbosity=0,
            )
            xgb_model.fit(X_train, y_train)
            pred = xgb_model.predict(X_test)
            target_results["XGBoost"] = {
                "metrics": _evaluate(y_test, pred),
                "feature_importance": dict(zip(feat_cols, xgb_model.feature_importances_.tolist())),
            }
            joblib.dump(xgb_model, models_dir / f"xgb_{target_key}.joblib")
        except Exception as e:
            print(f"  XGBoost skipped: {e}")

        # 4. LightGBM
        try:
            import lightgbm as lgb
            lgb_model = lgb.LGBMRegressor(
                n_estimators=80, max_depth=6, learning_rate=0.1,
                random_state=42, n_jobs=-1, verbose=-1,
            )
            lgb_model.fit(X_train, y_train)
            pred = lgb_model.predict(X_test)
            target_results["LightGBM"] = {
                "metrics": _evaluate(y_test, pred),
                "feature_importance": dict(zip(feat_cols, lgb_model.feature_importances_.tolist())),
            }
            joblib.dump(lgb_model, models_dir / f"lgb_{target_key}.joblib")
        except Exception as e:
            print(f"  LightGBM skipped: {e}")

        # 5. CatBoost
        try:
            from catboost import CatBoostRegressor
            cb = CatBoostRegressor(iterations=80, depth=6, learning_rate=0.1,
                                   random_state=42, verbose=0)
            cb.fit(X_train, y_train)
            pred = cb.predict(X_test)
            target_results["CatBoost"] = {
                "metrics": _evaluate(y_test, pred),
                "feature_importance": dict(zip(feat_cols, cb.feature_importances_.tolist())),
            }
            joblib.dump(cb, models_dir / f"cb_{target_key}.joblib")
        except Exception as e:
            print(f"  CatBoost skipped: {e}")

        # Select best model by R2
        best_name = max(target_results, key=lambda k: target_results[k]["metrics"]["R2"])
        target_results["best_model"] = best_name
        target_results["best_metrics"] = target_results[best_name]["metrics"]
        print(f"  Best: {best_name} — R²={target_results['best_metrics']['R2']}")

        all_results[target_key] = target_results

    # Save results
    report_dir = Path(cfg["paths"]["reports_dir"])
    with open(report_dir / "model_comparison.json", "w") as f:
        json.dump(all_results, f, indent=2)

    return all_results
