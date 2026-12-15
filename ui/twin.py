"""Digital Twin tab: geospatial what-if scenario. Returns the scenario for the reserve tab."""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from digital_twin import create_twin_deck, run_scenario
from ui.context import RouteContext


def render(ctx: RouteContext) -> dict:
    start = ctx.start
    end = ctx.end
    route = ctx.route
    successful = ctx.successful
    route_score = ctx.route_score

    st.subheader("Supply Chain Digital Twin")
    st.caption(
        "A geospatial simulation of the modeled energy corridor. Adjust a disruption and the scenario "
        "recalculates immediately from this route's current chokepoint risk signals."
    )
    # Every mapped chokepoint receives a finite current-risk value. When
    # there is no local snapshot, the displayed fallback is the current
    # route average instead of the invalid "NaN" previously shown.
    node_risks = {checkpoint.key: route_score for checkpoint in route}
    node_risks.update({
        item["chokepoint"].key: item["score"]["composite_score"]
        for item in successful
        if math.isfinite(item["score"]["composite_score"])
    })
    observed_keys = {item["chokepoint"].key for item in successful}
    control_col, result_col = st.columns([1, 1.4])
    with control_col:
        scenario_choices = ["No disruption", *[checkpoint.name for checkpoint in route]]
        selected_scenario = st.selectbox("Disruption location", scenario_choices)
        affected = next((checkpoint for checkpoint in route if checkpoint.name == selected_scenario), None)
        severity = st.slider(
            "Disruption severity", min_value=0, max_value=100,
            value=0 if affected is None else 50, step=5,
            disabled=affected is None,
            help="0 is normal operations; 100 represents a severe closure-level disruption in this illustrative model.",
        )
        if affected is None:
            st.info("Select a chokepoint to run a what-if scenario.")
            scenario = run_scenario(route_score, node_risks, None, 0)
        else:
            scenario = run_scenario(route_score, node_risks, affected.key, severity)
            st.caption(f"Stress-testing {affected.name} at {severity}% severity.")
    with result_col:
        risk_metric, delay_metric = st.columns(2)
        risk_metric.metric("Projected route risk", f"{scenario['projected_risk']:.1f} / 100", f"{scenario['risk_change']:+.1f}")
        if scenario["estimated_delay_days"] is None:
            delay_metric.metric("Extra transit time", "Not modelled")
        else:
            delay_metric.metric("Extra transit time", f"{scenario['estimated_delay_days']:.1f} days")
        if scenario["bypass"]:
            st.caption(f"**Bypass:** {scenario['bypass']}. **Source:** {scenario['source']}")
        if affected is not None and severity > 0:
            st.warning(
                "Scenario output is a planning stress test, not a prediction or a shipping instruction. "
                "It combines the selected shock with the current risk baseline."
            )
        else:
            st.success("Baseline simulation: no additional disruption applied.")
    st.pydeck_chart(
        create_twin_deck(
            start, end, route, node_risks,
            affected.key if affected and severity > 0 else None,
            {checkpoint.key for checkpoint in route if checkpoint.key not in observed_keys},
        ),
        width="stretch",
        height=460,
    )
    legend = pd.DataFrame([
        {"Map marker": "Blue", "Meaning": "Origin"},
        {"Map marker": "Purple", "Meaning": "Destination"},
        {"Map marker": "Green / amber / red", "Meaning": "Current low / medium / high risk chokepoint"},
        {"Map marker": "Red", "Meaning": "Selected disruption location"},
    ])
    with st.expander("Twin scope and assumptions"):
        st.dataframe(legend, hide_index=True, width="stretch")
        st.write(
            "The lines show the project's fixed, ordered chokepoint heuristic; they are not exact sailing tracks. "
            "Scenario risk increases by disruption severity, weighted by the selected chokepoint's current "
            "observed risk. Extra transit time is severity × the sourced full-closure reroute delay for that "
            "chokepoint (e.g. ~14 days via the Cape for Suez/Bab-el-Mandeb). Where no sourced figure exists, "
            "including Hormuz, which has no sea bypass, it is shown as not modelled rather than guessed."
        )
    return scenario
