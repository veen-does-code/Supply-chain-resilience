"""Method tab: scoring, data-selection and forecast methodology."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ml_forecast import selected_method
from risk_model import EVENT_WEIGHT, SENTIMENT_WEIGHT, risk_thresholds
from ui.context import RouteContext


def render(ctx: RouteContext) -> None:

    st.subheader("Score method")
    medium_cut, high_cut = risk_thresholds()
    st.write(
        f"Event risk: 60% Goldstein component + 40% AvgTone component. Composite: {EVENT_WEIGHT:.0%} Event risk + "
        f"{SENTIMENT_WEIGHT:.0%} VADER sentiment risk. If one source has no usable data, its weight is redistributed "
        "to the other rather than filled with a neutral value. AvgTone uses a logistic curve (scale 3) because real "
        "GDELT tone sits within roughly ±10; a linear ±100 scale made it almost constant."
    )
    st.write(
        "Events are matched to a chokepoint by location: within its radius, or in one of its countries when "
        "GDELT only has a country-level location. Live events cover a rolling 24-hour window of 15-minute exports. "
        "Articles count only if the headline names the chokepoint area; duplicates are counted once, and VADER "
        "is extended with shipping and conflict terms such as blockade, seized and reroute."
    )
    st.write(
        "Route risk is the highest chokepoint score (weakest link); the route mean is shown for context. "
        f"Categories are calibrated from the historical daily series: MEDIUM from the median ({medium_cut:.1f}), "
        f"HIGH from the 85th percentile ({high_cut:.1f})."
    )
    st.write("The Procurement Orchestrator tab reuses this exact scoring for every alternative origin — it is the same calculation applied to a different modeled route, not a separate model.")
    with st.expander("Experimental ML forecast"):
        method_name, backtest_mae = selected_method()
        st.write(
            "After three observations for the selected route, the dashboard forecasts the next snapshot. "
            "Each candidate method is backtested walk-forward (one step ahead, trained only on past values) on the "
            "historical daily series, and the lowest-error method is deployed. Persistence is always a candidate, "
            f"so a model is only used if it beats it. Currently selected: **{method_name}**. The current-risk score "
            "remains the primary decision signal."
        )
        if backtest_mae:
            st.dataframe(
                pd.DataFrame([{"Method": name, "Backtest MAE (risk points)": round(mae, 2), "Deployed": name == method_name} for name, mae in backtest_mae.items()]),
                width="stretch", hide_index=True,
            )
