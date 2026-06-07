"""Phase 8: Monitoring dashboard and KPI tracking."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Ensure project root is on path when run via `streamlit run` or directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config


def compute_kpis(panel: pd.DataFrame) -> dict:
    """Compute all monitoring KPIs."""
    baseline_rev = (panel["price_cny_kwh"] * panel["demand"]).sum()
    price_col = panel.get("dynamic_tariff", panel["price_cny_kwh"])
    dynamic_rev = (price_col * panel["demand"]).sum()

    return {
        "revenue_gain_pct": round((dynamic_rev - baseline_rev) / baseline_rev * 100, 2) if baseline_rev else 0,
        "total_revenue_baseline": round(float(baseline_rev), 2),
        "total_revenue_dynamic": round(float(dynamic_rev), 2),
        "avg_utilization": round(float(panel["utilization_rate"].mean()), 4),
        "avg_congestion_score": round(float(panel["congestion_score"].mean()), 4),
        "avg_waiting_time_min": round(float(panel["waiting_time_proxy"].mean()), 2),
        "peak_congestion_pct": round(float((panel["congestion_score"] > 0.85).mean() * 100), 1),
        "grids_overloaded": int((panel.groupby("grid_id")["utilization_rate"].mean() > 0.8).sum()),
        "grids_underutilized": int((panel.groupby("grid_id")["utilization_rate"].mean() < 0.3).sum()),
        "total_grids": int(panel["grid_id"].nunique()),
        "total_energy_kwh": round(float(panel["demand"].sum()), 2),
    }


def generate_dashboard_html(panel: pd.DataFrame, output_path: str | Path | None = None) -> str:
    """Generate interactive Plotly monitoring dashboard."""
    cfg = load_config()
    output_path = Path(output_path or f"{cfg['paths']['reports_dir']}/monitoring_dashboard.html")

    kpis = compute_kpis(panel)
    hourly = panel.groupby("hour").agg(
        utilization=("utilization_rate", "mean"),
        congestion=("congestion_score", "mean"),
        revenue=("revenue", "mean"),
        demand=("demand", "mean"),
    ).reset_index()

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Utilization by Hour", "Congestion by Hour",
                        "Revenue by Hour", "Demand by Hour"),
    )
    fig.add_trace(go.Bar(x=hourly["hour"], y=hourly["utilization"], name="Utilization"), row=1, col=1)
    fig.add_trace(go.Bar(x=hourly["hour"], y=hourly["congestion"], name="Congestion"), row=1, col=2)
    fig.add_trace(go.Bar(x=hourly["hour"], y=hourly["revenue"], name="Revenue"), row=2, col=1)
    fig.add_trace(go.Bar(x=hourly["hour"], y=hourly["demand"], name="Demand"), row=2, col=2)

    fig.update_layout(
        title=f"EV Charging Network KPI Dashboard | Revenue Gain: {kpis['revenue_gain_pct']}%",
        height=700, showlegend=False,
    )

    html = fig.to_html(full_html=True, include_plotlyjs="cdn")
    kpi_html = f"""
    <div style="font-family:Arial;padding:20px;background:#f5f5f5;">
    <h2>Key Performance Indicators</h2>
    <table border="1" cellpadding="8" style="border-collapse:collapse;">
    {"".join(f"<tr><td><b>{k}</b></td><td>{v}</td></tr>" for k, v in kpis.items())}
    </table></div>
    """
    full_html = kpi_html + html
    output_path.write_text(full_html)

    with open(output_path.with_suffix(".json"), "w") as f:
        json.dump(kpis, f, indent=2)

    print(f"Dashboard saved to {output_path}")
    return str(output_path)


def _load_panel() -> pd.DataFrame:
    cfg = load_config()
    panel_path = Path(cfg["paths"]["processed_dir"]) / "featured_panel.parquet"
    if not panel_path.exists():
        raise FileNotFoundError(
            f"Processed panel not found at {panel_path}. "
            "Run `python scripts/run_pipeline.py` first."
        )
    return pd.read_parquet(panel_path)


def _load_simulation() -> dict | None:
    cfg = load_config()
    sim_path = Path(cfg["paths"]["reports_dir"]) / "simulation_results.json"
    if sim_path.exists():
        with open(sim_path) as f:
            return json.load(f)
    return None


def run_streamlit_dashboard():
    """Launch Streamlit monitoring dashboard."""
    import streamlit as st

    st.set_page_config(
        page_title="EV Tariff Optimisation Dashboard",
        page_icon="⚡",
        layout="wide",
    )

    @st.cache_data
    def load_data():
        return _load_panel(), _load_simulation()

    try:
        panel, simulation = load_data()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    kpis = compute_kpis(panel)
    has_dynamic = "dynamic_tariff" in panel.columns

    st.title("EV Tariff Optimisation — Monitoring Dashboard")
    st.caption(
        f"247 grid zones · {len(panel):,} observations · "
        f"{'Dynamic tariffs applied' if has_dynamic else 'Baseline pricing (run pipeline for dynamic tariffs)'}"
    )

    # --- KPI row ---
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Revenue Gain", f"{kpis['revenue_gain_pct']}%")
    c2.metric("Avg Utilization", f"{kpis['avg_utilization']:.1%}")
    c3.metric("Avg Congestion", f"{kpis['avg_congestion_score']:.2f}")
    c4.metric("Avg Wait (min)", f"{kpis['avg_waiting_time_min']:.1f}")
    c5.metric("Total Energy (MWh)", f"{kpis['total_energy_kwh'] / 1e6:.1f}")

    c6, c7, c8, c9 = st.columns(4)
    c6.metric("Baseline Revenue (CNY)", f"{kpis['total_revenue_baseline']:,.0f}")
    c7.metric("Dynamic Revenue (CNY)", f"{kpis['total_revenue_dynamic']:,.0f}")
    c8.metric("Overloaded Grids (>80%)", kpis["grids_overloaded"])
    c9.metric("Underutilized Grids (<30%)", kpis["grids_underutilized"])

    tab_overview, tab_hourly, tab_grids, tab_sim = st.tabs(
        ["Overview", "Hourly Trends", "Grid Explorer", "Simulation"]
    )

    with tab_overview:
        hourly = panel.groupby("hour").agg(
            utilization=("utilization_rate", "mean"),
            congestion=("congestion_score", "mean"),
            demand=("demand", "sum"),
            revenue=("revenue", "sum"),
        ).reset_index()

        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=("Utilization by Hour", "Congestion by Hour",
                            "Demand by Hour (kWh)", "Revenue by Hour (CNY)"),
        )
        fig.add_trace(go.Bar(x=hourly["hour"], y=hourly["utilization"], marker_color="#2563eb"), row=1, col=1)
        fig.add_trace(go.Bar(x=hourly["hour"], y=hourly["congestion"], marker_color="#dc2626"), row=1, col=2)
        fig.add_trace(go.Bar(x=hourly["hour"], y=hourly["demand"], marker_color="#16a34a"), row=2, col=1)
        fig.add_trace(go.Bar(x=hourly["hour"], y=hourly["revenue"], marker_color="#9333ea"), row=2, col=2)
        fig.update_layout(height=600, showlegend=False, title_text="Network KPIs by Hour of Day")
        st.plotly_chart(fig, use_container_width=True)

    with tab_hourly:
        metric = st.selectbox(
            "Select metric",
            ["utilization_rate", "congestion_score", "demand", "revenue"],
            format_func=lambda x: x.replace("_", " ").title(),
        )
        weekday_filter = st.radio("Day type", ["All", "Weekday", "Weekend"], horizontal=True)
        filtered = panel.copy()
        if weekday_filter == "Weekday":
            filtered = filtered[~filtered["is_weekend"].astype(bool)]
        elif weekday_filter == "Weekend":
            filtered = filtered[filtered["is_weekend"].astype(bool)]

        hourly_metric = filtered.groupby("hour")[metric].mean()
        st.line_chart(hourly_metric)

        if has_dynamic:
            price_hourly = filtered.groupby("hour").agg(
                baseline=("price_cny_kwh", "mean"),
                dynamic=("dynamic_tariff", "mean"),
            )
            st.subheader("Tariff Comparison (CNY/kWh)")
            st.line_chart(price_hourly)

    with tab_grids:
        grid_stats = (
            panel.groupby("grid_id")
            .agg(
                avg_util=("utilization_rate", "mean"),
                avg_congestion=("congestion_score", "mean"),
                total_demand=("demand", "sum"),
                total_revenue=("revenue", "sum"),
                is_cbd=("is_cbd", "max"),
            )
            .reset_index()
            .sort_values("avg_util", ascending=False)
        )
        top_n = st.slider("Show top N grids by utilization", 5, 50, 15)
        st.subheader(f"Top {top_n} Grids by Utilization")
        st.dataframe(grid_stats.head(top_n), use_container_width=True, hide_index=True)

        selected_grid = st.selectbox("Inspect grid", sorted(panel["grid_id"].unique()))
        grid_panel = panel[panel["grid_id"] == selected_grid]
        grid_hourly = grid_panel.groupby("hour").agg(
            utilization=("utilization_rate", "mean"),
            demand=("demand", "mean"),
        )
        st.subheader(f"Grid {selected_grid} — Hourly Profile")
        st.line_chart(grid_hourly)

    with tab_sim:
        if simulation:
            st.subheader("Fixed vs Dynamic Pricing Simulation")
            fixed = simulation["fixed_pricing"]
            dynamic = simulation["dynamic_pricing"]
            improvements = simulation.get("improvements", {})

            sc1, sc2, sc3, sc4 = st.columns(4)
            sc1.metric(
                "Revenue Uplift",
                f"{simulation.get('revenue_gain_pct', 0):.1f}%",
                delta=f"+{(dynamic['total_revenue'] - fixed['total_revenue']):,.0f} CNY",
            )
            sc2.metric(
                "Congestion Change",
                f"{improvements.get('avg_congestion', {}).get('change_pct', 0):.1f}%",
            )
            sc3.metric(
                "Demand Shift",
                f"{improvements.get('total_demand_kwh', {}).get('change_pct', 0):.1f}%",
            )
            sc4.metric(
                "Utilization Change",
                f"{improvements.get('avg_utilization', {}).get('change_pct', 0):.1f}%",
            )

            compare_df = pd.DataFrame({
                "Metric": ["Total Revenue", "Avg Utilization", "Avg Congestion",
                           "Total Demand (kWh)", "Avg Waiting Time"],
                "Fixed Pricing": [
                    fixed["total_revenue"], fixed["avg_utilization"],
                    fixed["avg_congestion"], fixed["total_demand_kwh"],
                    fixed["avg_waiting_time"],
                ],
                "Dynamic Pricing": [
                    dynamic["total_revenue"], dynamic["avg_utilization"],
                    dynamic["avg_congestion"], dynamic["total_demand_kwh"],
                    dynamic["avg_waiting_time"],
                ],
            })
            st.dataframe(compare_df, use_container_width=True, hide_index=True)
        else:
            st.info(
                "Simulation results not found. Run `python scripts/run_pipeline.py` "
                "to generate `simulation_results.json`."
            )


if __name__ == "__main__":
    run_streamlit_dashboard()
