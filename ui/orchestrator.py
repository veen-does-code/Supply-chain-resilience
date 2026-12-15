"""Procurement Orchestrator tab: ranks origin × routing options by modeled risk."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from route_scoring import score_route
from routes import (
    DEFAULT_VARIANT,
    VARIANT_TRANSIT_NOTES,
    alternative_origins,
    route_variants,
)
from transit import pareto_efficient, transit_days
from ui.context import RouteContext, route_path_label


def render(ctx: RouteContext) -> None:
    start = ctx.start
    end = ctx.end
    variant = ctx.variant
    variants = ctx.variants
    all_events = ctx.all_events
    event_status = ctx.event_status
    offline = ctx.offline
    result = ctx.result
    route_score = ctx.route_score
    category = ctx.category

    st.subheader("Adaptive Procurement Orchestrator")
    st.caption(
        "Ranks alternative sourcing origins *and* sea routes (e.g. Suez vs a Cape of Good Hope diversion) to the "
        "same destination by modeled current risk. It does not account for cost, contract terms, refinery "
        "compatibility, or the feasibility of switching sources. It is a risk-ranking aid for a procurement "
        "team to act on, not an automated sourcing decision."
    )
    options = [(start, label, chokepoints) for label, chokepoints in variants.items()]
    for origin in alternative_origins(end, start):
        options.extend((origin, label, chokepoints) for label, chokepoints in (route_variants(origin, end) or {}).items())
    open_ocean = [f"{origin} ({label})" for origin, label, chokepoints in options if not chokepoints]
    options = [option for option in options if option[2]]

    if len(options) <= 1:
        st.info("No alternative origin or routing has a modeled, scoreable route to this destination in the fixed rules table.")
    else:
        current_complete = result["is_complete"]
        rows, coverage_notes = [], {}
        with st.spinner("Scoring alternative origins and routings..."):
            for origin, label, chokepoints in options:
                is_current = origin == start and label == variant
                option_result = result if is_current else score_route(chokepoints, all_events, event_status, st.session_state.refresh_nonce, offline)
                name = origin if label == DEFAULT_VARIANT else f"{origin} — {label}"
                coverage_notes[name] = option_result["excluded"]
                complete = option_result["is_complete"]
                rows.append({
                    "Option": name,
                    "Modeled route": route_path_label(origin, chokepoints, end),
                    "Comparable risk": option_result["score"] if complete else None,
                    "Observed partial risk": option_result["score"] if option_result["score"] is not None and not complete else None,
                    "Category": option_result["category"],
                    "Status": ("Current selection • " if is_current else "") + ("Ready to compare" if complete else "Insufficient coverage"),
                    "Δ vs current": option_result["score"] - route_score if current_complete and complete else None,
                    "Coverage": f"{len(option_result['successful'])}/{len(chokepoints)}",
                    "Transit (days)": transit_days(origin, end, label),
                    "Transit note": VARIANT_TRANSIT_NOTES.get(label, ""),
                    "_current": is_current,
                })

        ranking = pd.DataFrame(rows).sort_values(["Comparable risk", "Observed partial risk"], na_position="last").reset_index(drop=True)
        comparable_risk = [None if pd.isna(value) else float(value) for value in ranking["Comparable risk"]]
        ranking["Best trade-off"] = pareto_efficient(comparable_risk, ranking["Transit (days)"].tolist())
        st.dataframe(
            ranking.drop(columns="_current"),
            width="stretch",
            hide_index=True,
            column_config={
                "Comparable risk": st.column_config.NumberColumn("Comparable risk", format="%.2f", help="Only shown when every modeled chokepoint has a current score."),
                "Observed partial risk": st.column_config.NumberColumn("Observed partial risk", format="%.2f", help="Uses only currently observed chokepoints; do not compare this value across routes with different coverage."),
                "Δ vs current": st.column_config.NumberColumn(format="%+.2f"),
                "Coverage": st.column_config.TextColumn("Coverage", help="Usable chokepoints / total chokepoints modeled on that route. Matching scores usually mean matching coverage — check here before assuming a tie is a bug."),
                "Transit (days)": st.column_config.NumberColumn(format="%.1f", help="Approximate one-way sailing time at 14 knots along modeled sea lanes, calibrated to EIA Gulf→ARA voyage times."),
                "Best trade-off": st.column_config.CheckboxColumn(help="No other fully covered option is both lower-risk and faster (Pareto-efficient)."),
            },
        )
        chart_data = ranking.dropna(subset=["Comparable risk", "Transit (days)"])
        if len(chart_data) >= 2:
            chart_data = chart_data.assign(
                Frontier=chart_data["Best trade-off"].map({True: "Best trade-off", False: "Dominated"}),
                Label=chart_data["Option"].where(chart_data["Best trade-off"] == True, ""),  # noqa: E712
            )
            chart = px.scatter(
                chart_data, x="Transit (days)", y="Comparable risk", color="Frontier", hover_name="Option", text="Label",
                color_discrete_map={"Best trade-off": "#16a34a", "Dominated": "#94a3b8"},
                labels={"Comparable risk": "Modeled risk (lower is better)", "Transit (days)": "Transit days (lower is better)"},
            )
            chart.update_traces(textposition="top center", marker=dict(size=12))
            chart.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), legend_title_text="")
            st.plotly_chart(chart, width="stretch")
            st.caption("Green options are Pareto-efficient: nothing else is both lower-risk and faster. Choosing among them is a trade-off between risk and time.")
        if open_ocean:
            st.caption("Open-ocean corridors with no modeled chokepoint are not ranked: " + ", ".join(open_ocean) + ".")

        if any(len(notes) > 0 for notes in coverage_notes.values()):
            with st.expander("Why coverage isn't full for every option"):
                for name, notes in coverage_notes.items():
                    st.caption(f"{name}: " + (" • ".join(notes) if notes else "all modeled chokepoints had usable data."))

        comparable = ranking.dropna(subset=["Comparable risk"])
        best = comparable.iloc[0] if not comparable.empty else None
        current_name = start if variant == DEFAULT_VARIANT else f"{start} — {variant}"
        if not current_complete:
            st.warning("A comparison is paused until every chokepoint on the current route has usable current data. Partial scores are shown for monitoring only.")
        elif best is not None and not bool(best["_current"]) and best["Comparable risk"] < route_score - 0.01:
            current_days = transit_days(start, end, variant)
            extra = (best["Transit (days)"] - current_days) if current_days is not None and pd.notna(best["Transit (days)"]) else None
            note = f" Trade-off: {extra:+.1f} days of transit." if extra is not None else ""
            st.success(
                f"Lower modeled risk available: **{best['Option']}** instead of **{current_name}** would change "
                f"the modeled route risk from {route_score:.2f} ({category}) to {best['Comparable risk']:.2f} "
                f"({best['Category']}).{note}"
            )
        elif best is not None:
            st.info(f"{current_name} is already the lowest modeled-risk option among those evaluated for this destination.")
        else:
            st.warning("No option has complete current-data coverage yet, so no recommendation is shown.")
