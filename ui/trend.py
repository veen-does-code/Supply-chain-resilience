"""Trend tab: persisted route-risk observations."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from risk_model import risk_thresholds
from ui.context import RouteContext


def render(ctx: RouteContext) -> None:
    trend_history = ctx.trend_history

    st.subheader("Live route-risk observations")
    if len(trend_history) == 1:
        st.caption("First observation for this route. Refresh live data to add a comparable observation; history is saved on this device.")
    trend = px.line(trend_history, x="fetched_at", y="risk_score", markers=True, labels={"fetched_at": "Snapshot time", "risk_score": "Route risk (0–100)"})
    medium_cut, high_cut = risk_thresholds()
    trend.add_hline(y=medium_cut, line_dash="dot", line_color="#999999", annotation_text="Medium")
    trend.add_hline(y=high_cut, line_dash="dot", line_color="#999999", annotation_text="High")
    trend.update_layout(yaxis_range=[0, 100], margin=dict(l=10, r=10, t=20, b=10), showlegend=False)
    st.plotly_chart(trend, width="stretch")
