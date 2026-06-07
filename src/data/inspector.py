"""Phase 1: Data understanding, schema inspection, and quality reporting."""

from __future__ import annotations

import json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from src.config import load_config, PROJECT_ROOT
from src.data.loader import load_urbanev_raw, load_acn_raw, get_grid_columns


# Inferred data dictionary based on schema inspection
DATA_DICTIONARY = {
    "stations.csv": {
        "description": "Physical EV charging station locations in Shenzhen",
        "granularity": "station-level",
        "columns": {
            "station_id": "Unique station identifier (1-1706)",
            "latitude": "WGS84 latitude (Shenzhen ~22.5°N)",
            "longitude": "WGS84 longitude (Shenzhen ~114°E)",
            "fast": "Number of DC fast chargers at station",
            "slow": "Number of AC slow chargers at station",
            "count": "Total charger count (fast + slow)",
        },
    },
    "information.csv": {
        "description": "Grid-level charging zone metadata (UrbanEV aggregation unit)",
        "granularity": "grid-level",
        "columns": {
            "num": "Row index",
            "grid": "Grid zone ID — joins to occupancy/volume/duration/price columns",
            "count": "Total chargers in grid zone",
            "fast_count": "Fast chargers in grid",
            "slow_count": "Slow chargers in grid",
            "area": "Grid area in km²",
            "lon": "Grid centroid longitude",
            "la": "Grid centroid latitude",
            "CBD": "Central Business District flag (1=CBD, 0=non-CBD)",
            "dynamic_pricing": "Whether grid already has dynamic pricing (1=yes)",
        },
    },
    "time.csv": {
        "description": "Timestamp index for all time-series files (5-minute intervals)",
        "granularity": "temporal index",
        "columns": {
            "month": "Month (6-9, Jun-Sep 2022)",
            "day": "Day of month",
            "year": "Year (2022)",
            "hour": "Hour (0-23)",
            "minute": "Minute (0,5,10,...,55)",
            "second": "Second (always 0)",
        },
        "note": "Row index + 1 = timestamp column in occupancy/volume/duration/price",
    },
    "occupancy.csv": {
        "description": "Number of occupied chargers per grid at each 5-min interval",
        "granularity": "grid × timestamp",
        "columns": {
            "timestamp": "Integer index (1-8640), maps to time.csv",
            "grid_*": "Count of currently occupied chargers in grid zone",
        },
        "unit": "charger count (integer)",
    },
    "volume.csv": {
        "description": "Energy delivered (kWh) per grid per 5-min interval",
        "granularity": "grid × timestamp",
        "columns": {
            "timestamp": "Integer index",
            "grid_*": "Energy volume in kWh for the interval",
        },
        "unit": "kWh",
    },
    "duration.csv": {
        "description": "Total charging duration (hours) per grid per 5-min interval",
        "granularity": "grid × timestamp",
        "columns": {
            "timestamp": "Integer index",
            "grid_*": "Aggregate charging duration in hours",
        },
        "unit": "hours",
    },
    "price.csv": {
        "description": "Electricity tariff per grid per 5-min interval",
        "granularity": "grid × timestamp",
        "columns": {
            "timestamp": "Integer index",
            "grid_*": "Price in CNY/kWh (range ~0.25-1.34)",
        },
        "unit": "CNY/kWh",
    },
    "adj.csv": {
        "description": "Spatial adjacency matrix between grid zones (graph edges)",
        "granularity": "grid × grid",
        "columns": {
            "node_id": "Source grid ID",
            "grid_*": "Binary adjacency (1=neighbors, 0=not)",
        },
    },
    "distance.csv": {
        "description": "Pairwise geographic distance between grid centroids",
        "granularity": "grid × grid",
        "columns": {
            "Unnamed: 0": "Row index",
            "grid_*": "Distance in km between grid centroids",
        },
        "unit": "km",
    },
    "acndata_sessions.json.xlsx": {
        "description": "ACN (Adaptive Charging Network) session-level charging records",
        "granularity": "session-level",
        "site": "Caltech campus, Apr-Dec 2018",
        "key_columns": {
            "sessionID": "Unique session identifier",
            "connectionTime": "Vehicle plug-in timestamp",
            "disconnectTime": "Vehicle unplug timestamp",
            "doneChargingTime": "Charging completion timestamp",
            "kWhDelivered": "Energy delivered during session",
            "stationID": "Charger station identifier",
            "siteID": "Site identifier",
            "clusterID": "Charger cluster ID",
            "kWhRequested": "Requested energy (if provided)",
            "minutesAvailable": "Available charging window",
        },
    },
}


def inspect_dataset(name: str, df: pd.DataFrame) -> dict:
    """Generate comprehensive schema and quality report for one dataset."""
    report = {
        "dataset": name,
        "rows": len(df),
        "columns": len(df.columns),
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1e6, 2),
        "dtypes": {c: str(df[c].dtype) for c in df.columns},
        "missing_values": {},
        "missing_pct": {},
        "duplicates": int(df.duplicated().sum()),
        "numeric_summary": {},
        "outliers_iqr": {},
    }

    for col in df.columns:
        missing = int(df[col].isna().sum())
        if missing > 0:
            report["missing_values"][col] = missing
            report["missing_pct"][col] = round(missing / len(df) * 100, 2)

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        desc = df[numeric_cols].describe()
        for col in numeric_cols[:20]:  # limit for readability
            report["numeric_summary"][col] = {
                "min": float(desc.loc["min", col]) if col in desc.columns else None,
                "max": float(desc.loc["max", col]) if col in desc.columns else None,
                "mean": round(float(desc.loc["mean", col]), 4) if col in desc.columns else None,
                "std": round(float(desc.loc["std", col]), 4) if col in desc.columns else None,
            }
            q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                n_outliers = int(((df[col] < lower) | (df[col] > upper)).sum())
                if n_outliers > 0:
                    report["outliers_iqr"][col] = n_outliers

    if name in TIME_SERIES_NAMES:
        grid_cols = get_grid_columns(df)
        sample_col = grid_cols[0]
        report["n_grids"] = len(grid_cols)
        report["grid_id_range"] = f"{min(int(c) for c in grid_cols)} - {max(int(c) for c in grid_cols)}"
        report["sample_grid_stats"] = {
            sample_col: report["numeric_summary"].get(sample_col, {}),
        }

    return report


TIME_SERIES_NAMES = {"occupancy", "volume", "duration", "price"}


def map_relationships(datasets: dict) -> dict:
    """Document inter-dataset relationships."""
    info = datasets["information"]
    grid_ids_info = set(info["grid"].astype(int))
    occ_grids = set(int(c) for c in get_grid_columns(datasets["occupancy"]))

    time_rows = len(datasets["time"])
    ts_rows = len(datasets["occupancy"])

    return {
        "temporal_alignment": {
            "time.csv_rows": time_rows,
            "timeseries_rows": ts_rows,
            "aligned": time_rows == ts_rows,
            "interval": "5 minutes",
            "period": "2022-06-19 to 2022-09-18 (approx 92 days)",
            "join_key": "time.csv row index (0-based) + 1 = timestamp column",
        },
        "spatial_units": {
            "stations.csv": "1706 individual stations (station_id)",
            "information.csv": f"{len(info)} grid zones (grid)",
            "timeseries_grids": len(occ_grids),
            "grids_in_info": len(grid_ids_info),
            "grids_in_timeseries_not_info": len(occ_grids - grid_ids_info),
            "note": "Time-series use grid IDs; stations.csv uses separate station_id",
        },
        "fact_tables": {
            "occupancy": "Occupied charger count → utilization = occupancy / count",
            "volume": "Energy kWh → demand proxy",
            "duration": "Charging hours → load intensity",
            "price": "Tariff CNY/kWh → revenue = volume × price",
        },
        "graph_structure": {
            "adj.csv": "Binary adjacency for spatial features & congestion spillover",
            "distance.csv": "Continuous distance for spatial clustering",
        },
        "acn_complement": {
            "role": "Session-level granularity for waiting time & user behavior",
            "join": "Independent dataset; enriches duration/occupancy patterns",
        },
    }


def run_full_inspection(output_dir: str | Path | None = None) -> dict:
    """Execute Phase 1: inspect all datasets and write reports."""
    cfg = load_config()
    output_dir = Path(output_dir or cfg["paths"]["reports_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading UrbanEV datasets...")
    datasets = load_urbanev_raw()
    print("Loading ACN dataset...")
    acn = load_acn_raw()

    schema_reports = {}
    for name, df in datasets.items():
        print(f"  Inspecting {name}.csv ...")
        schema_reports[name] = inspect_dataset(name, df)

    print("  Inspecting ACN sessions...")
    schema_reports["acn_sessions"] = inspect_dataset("acn_sessions", acn)

    relationships = map_relationships(datasets)
    quality_summary = {
        "generated_at": datetime.now().isoformat(),
        "total_datasets": len(schema_reports),
        "total_rows": sum(r["rows"] for r in schema_reports.values()),
        "datasets_with_missing": [
            k for k, v in schema_reports.items() if v.get("missing_values")
        ],
        "datasets_with_duplicates": [
            k for k, v in schema_reports.items() if v.get("duplicates", 0) > 0
        ],
    }

    full_report = {
        "data_dictionary": DATA_DICTIONARY,
        "schema_reports": schema_reports,
        "relationships": relationships,
        "quality_summary": quality_summary,
    }

    # Write outputs
    with open(output_dir / "data_dictionary.json", "w") as f:
        json.dump(DATA_DICTIONARY, f, indent=2)

    with open(output_dir / "schema_report.json", "w") as f:
        json.dump(schema_reports, f, indent=2, default=str)

    with open(output_dir / "data_quality_report.json", "w") as f:
        json.dump({"quality_summary": quality_summary, "relationships": relationships}, f, indent=2)

    # Human-readable markdown report
    md = _generate_markdown_report(full_report)
    with open(output_dir / "PHASE1_DATA_UNDERSTANDING.md", "w") as f:
        f.write(md)

    print(f"\nPhase 1 complete. Reports saved to {output_dir}")
    return full_report


def _generate_markdown_report(report: dict) -> str:
    lines = [
        "# Phase 1: Data Understanding Report",
        f"\nGenerated: {report['quality_summary']['generated_at']}\n",
        "## Data Dictionary\n",
    ]
    for ds_name, meta in report["data_dictionary"].items():
        lines.append(f"### {ds_name}")
        lines.append(f"**{meta.get('description', '')}**")
        lines.append(f"- Granularity: {meta.get('granularity', 'N/A')}")
        cols = meta.get("columns") or meta.get("key_columns", {})
        for col, desc in cols.items():
            lines.append(f"  - `{col}`: {desc}")
        lines.append("")

    lines.append("## Schema Summary\n")
    lines.append("| Dataset | Rows | Cols | Missing Cols | Duplicates |")
    lines.append("|---------|------|------|--------------|------------|")
    for name, sr in report["schema_reports"].items():
        n_missing = len(sr.get("missing_values", {}))
        lines.append(
            f"| {name} | {sr['rows']:,} | {sr['columns']} | {n_missing} | {sr.get('duplicates', 0)} |"
        )

    lines.append("\n## Relationship Map\n")
    rel = report["relationships"]
    for section, content in rel.items():
        lines.append(f"### {section.replace('_', ' ').title()}")
        if isinstance(content, dict):
            for k, v in content.items():
                lines.append(f"- **{k}**: {v}")
        lines.append("")

    return "\n".join(lines)


if __name__ == "__main__":
    run_full_inspection()
