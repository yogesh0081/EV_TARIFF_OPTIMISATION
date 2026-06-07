"""Dataset loading utilities for UrbanEV and ACN datasets."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
from src.config import load_config

URBANEV_FILES = [
    "adj.csv", "distance.csv", "duration.csv", "information.csv",
    "occupancy.csv", "price.csv", "stations.csv", "time.csv", "volume.csv",
]

TIME_SERIES_FILES = ["occupancy", "volume", "duration", "price"]


def load_urbanev_raw(data_dir: str | Path | None = None) -> dict[str, pd.DataFrame]:
    """Load all UrbanEV Shenzhen CSV files."""
    cfg = load_config()
    data_dir = Path(data_dir or cfg["paths"]["urbanev_dir"])
    datasets = {}
    for fname in URBANEV_FILES:
        key = fname.replace(".csv", "")
        datasets[key] = pd.read_csv(data_dir / fname)
    return datasets


def load_acn_raw(acn_path: str | Path | None = None) -> pd.DataFrame:
    """Load ACN charging session data."""
    cfg = load_config()
    path = Path(acn_path or cfg["paths"]["acn_file"])
    return pd.read_excel(path)


def get_grid_columns(df: pd.DataFrame) -> list:
    """Extract grid ID column names from wide-format time series."""
    return [c for c in df.columns if c != "timestamp"]


def melt_timeseries(df: pd.DataFrame, value_name: str) -> pd.DataFrame:
    """Convert wide time-series (timestamp × grid) to long format."""
    grid_cols = get_grid_columns(df)
    long = df.melt(id_vars=["timestamp"], value_vars=grid_cols,
                   var_name="grid_id", value_name=value_name)
    long["grid_id"] = long["grid_id"].astype(int)
    long["timestamp"] = long["timestamp"].astype(int)
    return long
