"""Phase 4: Exploratory Data Analysis with publication-quality visualizations."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from src.config import load_config

plt.style.use("seaborn-v0_8-whitegrid")
COLORS = ["#2E86AB", "#A23B72", "#F18F01", "#C73E1D", "#3B1F2B"]


def _savefig(name: str, fig_dir: Path):
    plt.tight_layout()
    plt.savefig(fig_dir / name, dpi=150, bbox_inches="tight")
    plt.close()


def plot_hourly_demand(panel: pd.DataFrame, fig_dir: Path) -> dict:
    hourly = panel.groupby("hour").agg(
        demand=("demand", "mean"),
        utilization=("utilization_rate", "mean"),
        revenue=("revenue", "mean"),
    ).reset_index()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col, title in zip(axes, ["demand", "utilization", "revenue"],
                               ["Hourly Demand (kWh)", "Hourly Utilization", "Hourly Revenue (CNY)"]):
        ax.bar(hourly["hour"], hourly[col], color=COLORS[0], alpha=0.85)
        ax.set_xlabel("Hour of Day")
        ax.set_ylabel(title)
        ax.set_title(title)
    _savefig("01_hourly_demand_utilization_revenue.png", fig_dir)

    peak_hour = int(hourly.loc[hourly["demand"].idxmax(), "hour"])
    return {"peak_demand_hour": peak_hour, "hourly_stats": hourly.to_dict()}


def plot_weekday_patterns(panel: pd.DataFrame, fig_dir: Path) -> dict:
    weekday = panel.groupby("weekday").agg(
        demand=("demand", "mean"), utilization=("utilization_rate", "mean")
    ).reset_index()
    weekday["day_name"] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(7)
    w = 0.35
    ax.bar(x - w/2, weekday["demand"], w, label="Demand", color=COLORS[0])
    ax.bar(x + w/2, weekday["utilization"] * weekday["demand"].max(), w,
           label="Utilization (scaled)", color=COLORS[1])
    ax.set_xticks(x)
    ax.set_xticklabels(weekday["day_name"])
    ax.legend()
    ax.set_title("Weekday Demand & Utilization Patterns")
    _savefig("02_weekday_patterns.png", fig_dir)
    return {"weekday_demand": weekday.to_dict()}


def plot_station_utilization(panel: pd.DataFrame, fig_dir: Path) -> dict:
    station_stats = panel.groupby("grid_id").agg(
        avg_util=("utilization_rate", "mean"),
        max_util=("utilization_rate", "max"),
        total_revenue=("revenue", "sum"),
        total_demand=("demand", "sum"),
    ).reset_index()

    overloaded = station_stats.nlargest(15, "avg_util")
    underutilized = station_stats.nsmallest(15, "avg_util")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].barh(overloaded["grid_id"].astype(str), overloaded["avg_util"], color=COLORS[3])
    axes[0].set_title("Top 15 Overloaded Grids")
    axes[0].set_xlabel("Avg Utilization Rate")
    axes[1].barh(underutilized["grid_id"].astype(str), underutilized["avg_util"], color=COLORS[0])
    axes[1].set_title("Top 15 Underutilized Grids")
    axes[1].set_xlabel("Avg Utilization Rate")
    _savefig("03_station_utilization_ranking.png", fig_dir)

    return {
        "overloaded_grids": overloaded["grid_id"].tolist(),
        "underutilized_grids": underutilized["grid_id"].tolist(),
    }


def plot_congestion_heatmap(panel: pd.DataFrame, fig_dir: Path) -> dict:
    pivot = panel.pivot_table(
        index="hour", columns="weekday", values="congestion_score", aggfunc="mean"
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(pivot, cmap="YlOrRd", ax=ax, annot=False)
    ax.set_title("Congestion Score Heatmap (Hour × Weekday)")
    ax.set_xlabel("Weekday (0=Mon)")
    ax.set_ylabel("Hour")
    _savefig("04_congestion_heatmap.png", fig_dir)

    max_cong = panel.loc[panel["congestion_score"].idxmax()]
    return {
        "peak_congestion_hour": int(max_cong["hour"]),
        "peak_congestion_weekday": int(max_cong["weekday"]),
    }


def plot_spatial_demand(panel: pd.DataFrame, fig_dir: Path) -> dict:
    spatial = panel.groupby("grid_id").agg(
        lat=("latitude", "first"), lon=("longitude", "first"),
        demand=("demand", "sum"),
    ).dropna()

    fig, ax = plt.subplots(figsize=(10, 8))
    sc = ax.scatter(spatial["lon"], spatial["lat"], c=spatial["demand"],
                    cmap="hot", s=50, alpha=0.7)
    plt.colorbar(sc, label="Total Demand (kWh)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Spatial Demand Heatmap — Shenzhen EV Grids")
    _savefig("05_spatial_demand_heatmap.png", fig_dir)
    return {"n_grids_mapped": len(spatial)}


def plot_price_demand_relationship(panel: pd.DataFrame, fig_dir: Path) -> dict:
    sample = panel.sample(min(5000, len(panel)), random_state=42)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(sample["price_cny_kwh"], sample["demand"], alpha=0.3, c=COLORS[0], s=10)
    ax.set_xlabel("Price (CNY/kWh)")
    ax.set_ylabel("Demand (kWh)")
    ax.set_title("Price vs Demand Relationship")
    _savefig("06_price_demand_scatter.png", fig_dir)

    corr = panel[["price_cny_kwh", "demand"]].corr().iloc[0, 1]
    return {"price_demand_correlation": round(float(corr), 4)}


def plot_monthly_trends(panel: pd.DataFrame, fig_dir: Path) -> dict:
    monthly = panel.groupby("month").agg(
        demand=("demand", "sum"), revenue=("revenue", "sum"),
        utilization=("utilization_rate", "mean"),
    ).reset_index()

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.bar(monthly["month"], monthly["demand"], color=COLORS[0], alpha=0.7, label="Demand")
    ax2 = ax1.twinx()
    ax2.plot(monthly["month"], monthly["revenue"], "o-", color=COLORS[3], label="Revenue")
    ax1.set_xlabel("Month")
    ax1.set_title("Monthly Demand & Revenue Trends")
    _savefig("07_monthly_trends.png", fig_dir)
    return {"monthly": monthly.to_dict()}


def run_eda(panel: pd.DataFrame) -> dict:
    """Execute full EDA pipeline."""
    cfg = load_config()
    fig_dir = Path(cfg["paths"]["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("Running EDA...")
    insights = {}
    insights.update(plot_hourly_demand(panel, fig_dir))
    insights.update(plot_weekday_patterns(panel, fig_dir))
    insights.update(plot_station_utilization(panel, fig_dir))
    insights.update(plot_congestion_heatmap(panel, fig_dir))
    insights.update(plot_spatial_demand(panel, fig_dir))
    insights.update(plot_price_demand_relationship(panel, fig_dir))
    insights.update(plot_monthly_trends(panel, fig_dir))

    import json
    report_dir = Path(cfg["paths"]["reports_dir"])
    with open(report_dir / "eda_insights.json", "w") as f:
        json.dump(insights, f, indent=2, default=str)

    print(f"EDA complete. Figures saved to {fig_dir}")
    return insights
