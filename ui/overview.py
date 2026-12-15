"""Overview tab: route score, components, forecast and per-chokepoint breakdown."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ml_forecast import MINIMUM_LIVE_OBSERVATIONS
from risk_model import risk_thresholds
from ui.context import RouteContext, risk_status


def render(ctx: RouteContext) -> None:
    route = ctx.route
    route_label = ctx.route_label
    result = ctx.result
    successful = ctx.successful
    route_score = ctx.route_score
    category = ctx.category
    trend_history = ctx.trend_history
    forecast = ctx.forecast

    st.subheader(route_label)
    score_column, components_column, coverage_column, forecast_column = st.columns(4)
    score_column.metric("Route risk (weakest link)", f"{route_score:.1f} / 100")
    interval = result.get("interval")
    range_text = f"90% range {interval[0]:.1f}–{interval[1]:.1f} • " if interval else ""
    score_column.caption(f"{range_text}driven by {result['worst_chokepoint']} • route mean {result['mean_score']:.1f}")
    with components_column:
        st.metric("Usable chokepoints", f"{len(successful)} / {len(route)}")
        medium_cut, high_cut = risk_thresholds()
        st.caption(f"Thresholds: MEDIUM ≥ {medium_cut:.1f}, HIGH ≥ {high_cut:.1f}")
    with coverage_column:
        events_total = sum(item["score"]["event_count"] for item in successful)
        articles_total = sum(item["score"]["article_count"] for item in successful)
        st.metric("Evidence", f"{events_total:,} events / {articles_total:,} articles")
        st.caption("Sample size behind the scores; small samples have wide ranges.")
    with forecast_column:
        if forecast is None:
            st.metric("Forecast", "Collecting history")
            st.caption(f"Refresh {max(0, MINIMUM_LIVE_OBSERVATIONS - len(trend_history))} more time(s) for this route.")
        else:
            forecast_column.metric(
                "Experimental next snapshot",
                f"{forecast['predicted_score']:.2f} / 100",
                f"{forecast['change_from_current']:+.2f}",
            )
            forecast_column.caption(f"{forecast['predicted_category']} • {forecast['method']}")
    risk_status(category)
    if forecast is not None:
        st.info(
            f"Experimental forecast using {forecast['method']}, the method with the lowest walk-forward backtest error "
            "on the bundled historical series. It uses only this route's own observations. It is a planning signal, "
            "not a validated operational forecast."
        )
    if not result["is_complete"]:
        st.warning(
            f"Partial coverage: this observed route score uses {len(successful)} of {len(route)} chokepoints. "
            "It is useful for monitoring, but not suitable for ranking against a fully covered route."
        )
    st.subheader("Per-chokepoint breakdown")

    def interval_text(score: dict) -> str:
        return f"{score['interval'][0]:.1f}–{score['interval'][1]:.1f}" if score["interval"] else "n/a"

    breakdown = pd.DataFrame([
        {
            "Chokepoint": item["chokepoint"].name,
            "Risk score": item["score"]["composite_score"],
            "90% range": interval_text(item["score"]),
            "Category": item["score"]["category"],
            "Event risk (50%)": item["score"]["event_score"],
            "VADER risk (30%)": item["score"]["sentiment_score"],
            "Coverage anomaly (20%)": item["score"]["anomaly_score"],
            "Conflict share": item["score"]["conflict_share"],
            "Events": item["score"]["event_count"],
            "Articles": item["score"]["article_count"],
            "Data basis": item["data_basis"],
        }
        for item in successful
    ])
    number = st.column_config.NumberColumn(format="%.1f")
    st.dataframe(breakdown, width="stretch", hide_index=True, column_config={
        "Risk score": number, "Event risk (50%)": number, "VADER risk (30%)": number, "Coverage anomaly (20%)": number,
        "Conflict share": st.column_config.NumberColumn(format="percent"),
    })
    st.caption(
        "Weights shown are defaults; a missing component's weight is redistributed. The 90% range is a bootstrap "
        "over the events and articles behind each score."
    )
