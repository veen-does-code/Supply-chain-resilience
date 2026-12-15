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
    score_column.metric("Route risk (weakest link)", f"{route_score:.2f} / 100")
    score_column.caption(f"Driven by {result['worst_chokepoint']} • route mean {result['mean_score']:.1f}")
    with components_column:
        st.metric("Usable chokepoints", f"{len(successful)} / {len(route)}")
        medium_cut, high_cut = risk_thresholds()
        st.caption(f"Thresholds: MEDIUM ≥ {medium_cut:.1f}, HIGH ≥ {high_cut:.1f}")
    with coverage_column:
        event_values = [item["score"]["event_score"] for item in successful if item["score"]["event_score"] is not None]
        sentiment_values = [item["score"]["sentiment_score"] for item in successful if item["score"]["sentiment_score"] is not None]
        average_event = f"{sum(event_values) / len(event_values):.1f}" if event_values else "n/a"
        average_sentiment = f"{sum(sentiment_values) / len(sentiment_values):.1f}" if sentiment_values else "n/a"
        st.metric("Average components", f"{average_event} / {average_sentiment}")
        st.caption("Event / VADER")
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
    breakdown = pd.DataFrame([
        {"Chokepoint": item["chokepoint"].name, "Risk score": item["score"]["composite_score"], "Category": item["score"]["category"], "Data basis": item["data_basis"], "Event risk (60%)": item["score"]["event_score"], "VADER risk (40%)": item["score"]["sentiment_score"], "Events": len(item["events"]), "Articles": len(item["articles"])}
        for item in successful
    ])
    st.dataframe(breakdown, width="stretch", hide_index=True, column_config={"Risk score": st.column_config.NumberColumn(format="%.2f"), "Event risk (60%)": st.column_config.NumberColumn(format="%.2f"), "VADER risk (40%)": st.column_config.NumberColumn(format="%.2f")})
