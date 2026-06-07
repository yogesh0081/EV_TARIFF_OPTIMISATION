"""Phase 3: Advanced feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
from src.config import load_config


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Temporal features from datetime column."""
    out = df.copy()
    if "datetime" not in out.columns:
        return out

    out["hour"] = out["datetime"].dt.hour
    out["minute"] = out["datetime"].dt.minute
    out["day"] = out["datetime"].dt.day
    out["weekday"] = out["datetime"].dt.dayofweek
    out["month"] = out["datetime"].dt.month
    out["quarter"] = out["datetime"].dt.quarter
    out["is_weekend"] = (out["weekday"] >= 5).astype(int)
    out["is_peak_hour"] = out["hour"].isin([8, 9, 10, 17, 18, 19, 20]).astype(int)
    out["time_of_day"] = pd.cut(
        out["hour"],
        bins=[-1, 6, 12, 18, 24],
        labels=["night", "morning", "afternoon", "evening"],
    )
    return out


def add_demand_features(df: pd.DataFrame, lags: list | None = None) -> pd.DataFrame:
    """Rolling demand, lags, and station history."""
    cfg = load_config()
    lags = lags or cfg["forecasting"]["lag_periods"]
    windows = cfg["forecasting"]["rolling_windows"]
    out = df.copy()

    for lag in lags:
        out[f"demand_lag_{lag}"] = out.groupby("grid_id")["demand"].shift(lag)
        out[f"util_lag_{lag}"] = out.groupby("grid_id")["utilization_rate"].shift(lag)

    for w in windows:
        out[f"demand_roll_mean_{w}"] = (
            out.groupby("grid_id")["demand"]
            .transform(lambda x: x.rolling(w, min_periods=1).mean())
        )
        out[f"demand_roll_std_{w}"] = (
            out.groupby("grid_id")["demand"]
            .transform(lambda x: x.rolling(w, min_periods=1).std())
        )
        out[f"util_roll_mean_{w}"] = (
            out.groupby("grid_id")["utilization_rate"]
            .transform(lambda x: x.rolling(w, min_periods=1).mean())
        )

    out["demand_same_hour_yesterday"] = out.groupby(["grid_id", "hour"])["demand"].shift(288)  # 24h at 5min
    return out


def add_utilization_features(df: pd.DataFrame) -> pd.DataFrame:
    """Utilization rate and related metrics."""
    out = df.copy()
    out["utilization_rate"] = (
        out["duration_hours"] / (out["charger_capacity"] * (5 / 60))
    ).clip(0, 2)  # 5-min interval available time per charger

    # Alternative: occupancy-based (already computed in cleaner)
    if "occupancy" in out.columns:
        out["occ_utilization"] = (out["occupancy"] / out["charger_capacity"]).clip(0, 1.5)

    out["utilization_ma_12"] = (
        out.groupby("grid_id")["utilization_rate"]
        .transform(lambda x: x.rolling(12, min_periods=1).mean())
    )
    out["is_overloaded"] = (out["utilization_rate"] > 0.80).astype(int)
    out["is_underutilized"] = (out["utilization_rate"] < 0.30).astype(int)
    return out


def add_occupancy_features(df: pd.DataFrame) -> pd.DataFrame:
    """Occupancy density and ratio features."""
    out = df.copy()
    out["occupancy_ratio"] = (out["occupancy"] / out["charger_capacity"]).clip(0, 1.5)
    out["occupancy_density"] = out["occupancy"] / out["area"].replace(0, np.nan)
    out["occupancy_density"] = out["occupancy_density"].fillna(out["occupancy_density"].median())
    out["free_chargers"] = (out["charger_capacity"] - out["occupancy"]).clip(lower=0)
    return out


def add_revenue_features(df: pd.DataFrame) -> pd.DataFrame:
    """Revenue and pricing-derived features."""
    out = df.copy()
    out["revenue"] = out["volume_kwh"] * out["price_cny_kwh"]
    out["revenue_per_charger"] = out["revenue"] / out["charger_capacity"]
    out["revenue_roll_24"] = (
        out.groupby("grid_id")["revenue"]
        .transform(lambda x: x.rolling(288, min_periods=1).sum())
    )
    return out


def add_pricing_features(df: pd.DataFrame) -> pd.DataFrame:
    """Price elasticity proxy and demand response."""
    out = df.copy()
    out["price_change"] = out.groupby("grid_id")["price_cny_kwh"].diff()
    out["demand_change"] = out.groupby("grid_id")["demand"].diff()

    # Elasticity proxy: % demand change / % price change
    out["elasticity_proxy"] = np.where(
        out["price_change"].abs() > 0.001,
        (out["demand_change"] / out["demand"].replace(0, np.nan)) /
        (out["price_change"] / out["price_cny_kwh"].replace(0, np.nan)),
        0,
    )
    out["elasticity_proxy"] = out["elasticity_proxy"].clip(-5, 5).fillna(0)

    out["demand_response_score"] = -out["elasticity_proxy"]  # higher = more responsive
    out["price_vs_grid_avg"] = out["price_cny_kwh"] - out.groupby("timestamp")["price_cny_kwh"].transform("mean")
    return out


def add_congestion_features(df: pd.DataFrame) -> pd.DataFrame:
    """Congestion score, queue and waiting time proxies."""
    out = df.copy()
    out["congestion_score"] = (
        0.5 * out["occupancy_ratio"] +
        0.3 * out["utilization_rate"].clip(0, 1) +
        0.2 * (out["demand"] / out["demand"].quantile(0.95)).clip(0, 1)
    ).clip(0, 1)

    out["congestion_probability"] = (out["congestion_score"] > 0.85).astype(float)
    out["queue_proxy"] = (out["occupancy"] - out["charger_capacity"] * 0.9).clip(lower=0)
    out["waiting_time_proxy"] = out["queue_proxy"] * 5  # minutes assuming 5 min per queued vehicle
    return out


def add_spatial_features(df: pd.DataFrame, info_df: pd.DataFrame,
                         distance_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Spatial clustering and nearby station density."""
    out = df.copy()
    from sklearn.cluster import KMeans

    info = info_df.copy()
    if "grid_id" not in info.columns and "grid" in info.columns:
        info["grid_id"] = info["grid"].astype(int)
    if "latitude" not in info.columns and "la" in info.columns:
        info["latitude"] = info["la"]
    if "longitude" not in info.columns and "lon" in info.columns:
        info["longitude"] = info["lon"]

    coords = info[["grid_id", "latitude", "longitude"]].drop_duplicates()
    n_clusters = min(8, len(coords))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    coords["station_cluster"] = kmeans.fit_predict(coords[["latitude", "longitude"]])
    out = out.merge(coords[["grid_id", "station_cluster"]], on="grid_id", how="left")

    if distance_df is not None:
        # Nearby density: count grids within 2km
        grid_cols = [c for c in distance_df.columns if c not in ("Unnamed: 0", "node_id")]
        dist_matrix = distance_df[grid_cols].values
        nearby_counts = (dist_matrix < 2.0).sum(axis=1)
        density_map = dict(zip(
            [int(c) for c in grid_cols[:len(nearby_counts)]],
            nearby_counts[:len(grid_cols)],
        ))
        out["nearby_station_density"] = out["grid_id"].map(density_map).fillna(0)
    else:
        out["nearby_station_density"] = out.groupby("station_cluster")["grid_id"].transform("count")

    out["is_cbd"] = out["CBD"].fillna(0).astype(int)
    return out


def engineer_all_features(panel: pd.DataFrame, info_df: pd.DataFrame,
                          distance_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Run full feature engineering pipeline."""
    print("Engineering features...")
    df = panel.copy()
    df = add_time_features(df)
    df = add_utilization_features(df)
    df = add_occupancy_features(df)
    df = add_revenue_features(df)
    df = add_demand_features(df)
    df = add_pricing_features(df)
    df = add_congestion_features(df)
    df = add_spatial_features(df, info_df, distance_df)
    print(f"Feature matrix: {df.shape[1]} columns")
    return df
