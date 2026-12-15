"""Method tab: scoring, data-selection and forecast methodology."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ml_forecast import selected_method
from risk_model import ANOMALY_WEIGHT, DEFAULT_WEIGHTS, EVENT_WEIGHT, SENTIMENT_WEIGHT, risk_thresholds
from ui.context import RouteContext


def render(ctx: RouteContext) -> None:

    st.subheader("Score method")
    medium_cut, high_cut = risk_thresholds()
    w = DEFAULT_WEIGHTS
    st.write(
        f"**Event risk** per GDELT event: {w.goldstein:.0%} Goldstein + {w.tone:.0%} tone + {w.conflict:.0%} conflict "
        "indicator (QuadClass 3–4, verbal or material conflict), averaged weighted by mentions. The conflict term "
        "matters because Goldstein scores the event *type*: during a crisis most coverage is talks and statements, "
        "which Goldstein reads as cooperative. Tone uses a logistic curve (scale 3), because real GDELT tone sits "
        "within roughly ±10."
    )
    st.write(
        f"**Composite** = {EVENT_WEIGHT:.0%} event risk + {SENTIMENT_WEIGHT:.0%} VADER headline sentiment + "
        f"{ANOMALY_WEIGHT:.0%} coverage anomaly. The anomaly measures how far today's share of global GDELT events "
        "at the chokepoint sits above its own baseline, net of shifts common to all chokepoints that day (0 at "
        "normal, 100 at +3 SD). A component with no usable data has its weight redistributed."
    )
    st.write(
        "Events are matched to a chokepoint by location: within its radius, or in one of its countries when "
        "GDELT only has a country-level location. Live events cover a rolling 24-hour window of 15-minute exports. "
        "Articles count only if the headline names the chokepoint area; duplicates are counted once, and VADER "
        "is extended with shipping and conflict terms such as blockade, seized and reroute."
    )
    st.write(
        "Route risk is the highest chokepoint score (weakest link); the route mean is shown for context. "
        "Categories are calibrated on the pooled daily history of all eight chokepoints (`data/chokepoint_daily.csv`): "
        f"MEDIUM from the median ({medium_cut:.1f}), HIGH from the 85th percentile ({high_cut:.1f}). They are pooled "
        "rather than per-chokepoint so that a chokepoint in a months-long crisis isn't re-normalised into looking "
        "normal. The history has no article sentiment, so the thresholds are set on event + anomaly scores; live "
        "scores that include sentiment can sit a few points higher."
    )
    st.write(
        "Every score carries a 90% range from a bootstrap over its events and articles: a score built from a "
        "handful of items has a wide range, and one built from hundreds a narrow one."
    )
    st.write("The Procurement Orchestrator tab reuses this exact scoring for every alternative origin — it is the same calculation applied to a different modeled route, not a separate model.")
    with st.expander("Experimental forecast"):
        method_name, backtest_mae = selected_method()
        st.write(
            "After three observations for the selected route, the dashboard forecasts the next snapshot. "
            "Each candidate method is backtested walk-forward (one step ahead, trained only on past values) on every "
            "chokepoint's daily history, and the lowest-error method is deployed. Persistence is always a candidate, "
            f"so a model is only used if it beats it. Currently selected: **{method_name}**. The current-risk score "
            "remains the primary decision signal."
        )
        if backtest_mae:
            st.dataframe(
                pd.DataFrame([{"Method": name, "Backtest MAE (risk points)": round(mae, 2), "Deployed": name == method_name} for name, mae in backtest_mae.items()]),
                width="stretch", hide_index=True,
            )
