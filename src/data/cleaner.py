"""Phase 2: Data cleaning and preprocessing."""

import numpy as np
import pandas as pd
from src.config import load_config
from src.data.loader import load_urbanev_raw, load_acn_raw, melt_timeseries, get_grid_columns


def clean_time_index(time_df: pd.DataFrame) -> pd.DataFrame:
    """Build proper datetime index from time.csv components."""
    df = time_df.copy()
    df["datetime"] = pd.to_datetime(
        df[["year", "month", "day", "hour", "minute", "second"]]
    )
    df["timestamp"] = range(1, len(df) + 1)
    return df


def clean_information(info_df: pd.DataFrame) -> pd.DataFrame:
    """Clean grid metadata."""
    df = info_df.copy()
    df["grid_id"] = df["grid"].astype(int)
    df = df.rename(columns={"la": "latitude", "lon": "longitude"})
    df["charger_capacity"] = df["count"].clip(lower=1)
    return df


def clean_stations(stations_df: pd.DataFrame) -> pd.DataFrame:
    """Clean station locations."""
    df = stations_df.copy()
    df = df.drop_duplicates(subset=["station_id"])
    # Shenzhen bounding box sanity check
    df = df[
        (df["latitude"].between(22.4, 22.8)) &
        (df["longitude"].between(113.7, 114.5))
    ]
    return df


def clean_timeseries_wide(df: pd.DataFrame, value_name: str) -> pd.DataFrame:
    """Clean wide-format time series: handle negatives, cap outliers."""
    out = df.copy()
    grid_cols = get_grid_columns(out)
    for col in grid_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        out[col] = out[col].clip(lower=0)
    out["timestamp"] = out["timestamp"].astype(int)
    return out


def clean_acn_sessions(acn_df: pd.DataFrame) -> pd.DataFrame:
    """Clean ACN session records."""
    df = acn_df.copy()
    # Parse timestamps
    for col in ["connectionTime", "disconnectTime", "doneChargingTime"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce", utc=True)

    df["kWhDelivered"] = pd.to_numeric(df["kWhDelivered"], errors="coerce")
    df = df.dropna(subset=["connectionTime", "kWhDelivered"])
    df = df[df["kWhDelivered"] >= 0]

    # Session duration in minutes
    df["session_duration_min"] = (
        (df["disconnectTime"] - df["connectionTime"]).dt.total_seconds() / 60
    )
    df["charging_duration_min"] = (
        (df["doneChargingTime"] - df["connectionTime"]).dt.total_seconds() / 60
    )
    df["waiting_time_min"] = (
        df["session_duration_min"] - df["charging_duration_min"]
    ).clip(lower=0)

    df["hour"] = df["connectionTime"].dt.hour
    df["weekday"] = df["connectionTime"].dt.dayofweek
    df["month"] = df["connectionTime"].dt.month
    df["is_weekend"] = (df["weekday"] >= 5).astype(int)

    return df


def build_unified_panel(datasets: dict, time_df: pd.DataFrame, info_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge occupancy, volume, duration, price into unified long-format panel.
    One row per (timestamp, grid_id).
    """
    occ = melt_timeseries(datasets["occupancy"], "occupancy")
    vol = melt_timeseries(datasets["volume"], "volume_kwh")
    dur = melt_timeseries(datasets["duration"], "duration_hours")
    prc = melt_timeseries(datasets["price"], "price_cny_kwh")

    panel = occ.merge(vol, on=["timestamp", "grid_id"], how="outer")
    panel = panel.merge(dur, on=["timestamp", "grid_id"], how="outer")
    panel = panel.merge(prc, on=["timestamp", "grid_id"], how="outer")

    # Attach datetime
    time_clean = clean_time_index(time_df)
    panel = panel.merge(
        time_clean[["timestamp", "datetime", "hour", "minute"]],
        on="timestamp", how="left"
    )
    panel["day"] = panel["datetime"].dt.day
    panel["month"] = panel["datetime"].dt.month
    panel["weekday"] = panel["datetime"].dt.dayofweek
    panel["is_weekend"] = (panel["weekday"] >= 5).astype(int)

    # Attach grid metadata
    info = clean_information(info_df)
    panel = panel.merge(
        info[["grid_id", "charger_capacity", "fast_count", "slow_count",
              "area", "latitude", "longitude", "CBD", "dynamic_pricing"]],
        on="grid_id", how="left"
    )

    # Fill missing capacity with median
    panel["charger_capacity"] = panel["charger_capacity"].fillna(
        panel["charger_capacity"].median()
    ).clip(lower=1)

    # Core derived metrics
    panel["utilization_rate"] = (panel["occupancy"] / panel["charger_capacity"]).clip(0, 1.5)
    panel["revenue"] = panel["volume_kwh"] * panel["price_cny_kwh"]
    panel["demand"] = panel["volume_kwh"]
    panel["charging_load"] = panel["duration_hours"]

    # Handle missing numeric values
    for col in ["occupancy", "volume_kwh", "duration_hours", "price_cny_kwh"]:
        panel[col] = panel[col].fillna(0)

    panel["utilization_rate"] = panel["utilization_rate"].fillna(0)
    panel["revenue"] = panel["revenue"].fillna(0)

    return panel.sort_values(["grid_id", "timestamp"]).reset_index(drop=True)


def run_preprocessing(save: bool = True) -> tuple:
    """Execute Phase 2 preprocessing pipeline."""
    cfg = load_config()
    print("Loading raw data...")
    datasets = load_urbanev_raw()
    acn_raw = load_acn_raw()

    print("Cleaning datasets...")
    time_clean = clean_time_index(datasets["time"])
    info_clean = clean_information(datasets["information"])
    stations_clean = clean_stations(datasets["stations"])
    acn_clean = clean_acn_sessions(acn_raw)

    for key in ["occupancy", "volume", "duration", "price"]:
        datasets[key] = clean_timeseries_wide(datasets[key], key)

    print("Building unified panel...")
    panel = build_unified_panel(datasets, datasets["time"], datasets["information"])

    if save:
        out_dir = cfg["paths"]["processed_dir"]
        import os
        os.makedirs(out_dir, exist_ok=True)
        panel.to_parquet(f"{out_dir}/unified_panel.parquet", index=False)
        time_clean.to_parquet(f"{out_dir}/time_index.parquet", index=False)
        info_clean.to_parquet(f"{out_dir}/grid_info.parquet", index=False)
        stations_clean.to_parquet(f"{out_dir}/stations.parquet", index=False)
        acn_clean.to_parquet(f"{out_dir}/acn_sessions.parquet", index=False)
        datasets["adj"].to_parquet(f"{out_dir}/adjacency.parquet", index=False)
        datasets["distance"].to_parquet(f"{out_dir}/distance.parquet", index=False)
        print(f"Saved processed data to {out_dir}")

    print(f"Unified panel: {len(panel):,} rows × {len(panel.columns)} cols")
    print(f"Grids: {panel['grid_id'].nunique()}, Timestamps: {panel['timestamp'].nunique()}")
    return panel, acn_clean, datasets
