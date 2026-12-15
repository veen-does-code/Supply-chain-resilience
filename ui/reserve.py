"""Strategic Reserve tab: linear-program drawdown schedule for the twin scenario."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from reserve_optimizer import INDIA_IMPORTS_MBPD, RESERVE_PRESETS, optimise_reserve_drawdown
from ui.context import RouteContext


def render(ctx: RouteContext, scenario: dict) -> None:

    st.subheader("Strategic Reserve Optimisation Agent")
    st.caption(
        "Models a reserve drawdown schedule against the current digital-twin stress scenario. All quantities are in "
        "days of normal crude demand. Defaults use India's published reserve position."
    )
    reserve_controls, reserve_summary = st.columns([1, 1.4])
    with reserve_controls:
        preset = st.selectbox("Reserve position", list(RESERVE_PRESETS), index=0)
        preset_days = RESERVE_PRESETS[preset]["days"]
        if preset == "Custom":
            reserve_days = st.slider("Available reserve (days)", 1.0, 120.0, preset_days, step=0.5)
        else:
            reserve_days = preset_days
            st.caption(f"{RESERVE_PRESETS[preset]['source']}")
        st.caption(f"≈ {reserve_days * INDIA_IMPORTS_MBPD:.0f} million barrels at India's ~{INDIA_IMPORTS_MBPD} mb/d of crude imports.")
        safety_floor = st.slider(
            "Protected safety floor (days)", 0.0, float(max(0.5, reserve_days - 0.5)),
            float(round(min(2.0, reserve_days / 3), 1)), step=0.5,
        )
        horizon_days = st.select_slider("Planning horizon", options=[7, 14, 21, 30], value=14, format_func=lambda days: f"{days} days")
        max_release = st.slider(
            "Max release rate (% of daily demand)", 5, 100, 30, step=5,
            help="Assumed physical limit on how fast the reserve can be drawn down each day (not a published figure).",
        )
    reserve_schedule, reserve_result = optimise_reserve_drawdown(
        scenario["projected_risk"], reserve_days, safety_floor, horizon_days, max_release / 100
    )
    with reserve_summary:
        drawdown_metric, remaining_metric, peak_metric, worst_metric = st.columns(4)
        drawdown_metric.metric("Recommended drawdown", f"{reserve_result['total_drawdown']:.1f} days")
        remaining_metric.metric("Reserve after horizon", f"{reserve_result['reserve_remaining']:.1f} days")
        peak_metric.metric("Peak stress gap", f"{reserve_result['peak_gap_percent']:.1f}%")
        worst_metric.metric("Worst-day shortfall", f"{reserve_result['worst_day_uncovered_percent']:.1f}%")
        if reserve_result["uncovered_gap"] > 0:
            st.warning(
                f"The stress scenario leaves {reserve_result['uncovered_gap']:.2f} demand-days uncovered after "
                "protecting the selected safety floor and respecting the release-rate limit. Consider alternative "
                "sourcing, a higher release rate or a lower reserve floor."
            )
        else:
            st.success("The selected reserve can cover the illustrated gap while preserving the safety floor.")
    reserve_chart = px.line(
        reserve_schedule,
        x="Day",
        y="Reserve remaining (days)",
        markers=True,
        labels={"Reserve remaining (days)": "Reserve remaining (days of demand)"},
    )
    reserve_chart.add_hline(y=safety_floor, line_dash="dash", line_color="#f59e0b", annotation_text="Safety floor")
    reserve_chart.update_layout(margin=dict(l=10, r=10, t=25, b=10), showlegend=False)
    st.plotly_chart(reserve_chart, width="stretch")
    st.dataframe(
        reserve_schedule,
        width="stretch",
        hide_index=True,
        column_config={
            "Forecast supply gap (% of daily demand)": st.column_config.NumberColumn(format="%.1f%%"),
            "Recommended reserve drawdown (days)": st.column_config.NumberColumn(format="%.2f"),
            "Uncovered gap (% of daily demand)": st.column_config.NumberColumn(format="%.1f%%"),
            "Reserve remaining (days)": st.column_config.NumberColumn(format="%.2f"),
        },
    )
    st.info(
        "Linear program: minimise shortfall, where shortfall beyond 10% of daily demand costs 5× more than shortfall "
        "that demand restraint can absorb. Constraints are the daily release-rate limit and a safety floor that is "
        "never breached. A limited reserve is therefore spread to cap the worst days rather than spent on the first "
        "days. This is a planning optimisation, not a supply forecast or an operational order. The gap is a transparent "
        "risk-derived stress profile from the Digital Twin; it does not use inventory, refinery, demand, or contract data."
    )
