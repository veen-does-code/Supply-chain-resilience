"""Route-based, current-risk dashboard using live GDELT data."""

from __future__ import annotations

from datetime import datetime, timezone
import os

import pandas as pd
import streamlit as st

from history_store import load_history, record_observation
from live_gdelt import LiveDataError, available_replays, load_event_data, load_replay
from ml_forecast import forecast_next_snapshot
from route_scoring import score_route
from routes import DEFAULT_VARIANT, REGIONS, route_variants
from ui import evidence, method, orchestrator, overview, reserve, trend, twin, validation
from ui.context import RouteContext, route_path_label

st.set_page_config(page_title="Energy Route Risk", page_icon="⚡", layout="wide")


@st.cache_data(ttl=300, show_spinner=False)
def load_latest_events(refresh_nonce: int, offline: bool) -> tuple[pd.DataFrame, dict[str, str]]:
    return load_event_data(force_offline=offline)


@st.cache_data(show_spinner=False)
def load_replay_events(day: str) -> tuple[pd.DataFrame, dict[str, str]]:
    return load_replay(day)


def friendly_time(value: str) -> str:
    try:
        return datetime.fromisoformat(value).astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    except (TypeError, ValueError):
        return "an unknown time"


def record_live_observation(route_label: str, score: float, timestamp: str, source: str) -> pd.DataFrame:
    """Persist one observation per distinct data snapshot and return the route's full history."""
    record_observation(route_label, timestamp, score, source)
    return load_history(route_label)


def main() -> None:
    st.title("Energy Supply Route Risk Monitor")
    st.caption("Current GDELT signals for modeled energy-shipping chokepoints, with an experimental next-snapshot forecast after sufficient route history is collected.")

    if "refresh_nonce" not in st.session_state:
        st.session_state.refresh_nonce = 0

    with st.sidebar:
        st.header("Route selection")
        start = st.selectbox("Start region", REGIONS, index=0)
        end_choices = [region for region in REGIONS if region != start]
        end = st.selectbox("End region", end_choices, index=end_choices.index("Europe") if "Europe" in end_choices else 0)
        variants = route_variants(start, end) or {}
        variant = DEFAULT_VARIANT
        if len(variants) > 1:
            variant = st.radio("Routing", list(variants), help="Alternative sea routes for this pair, e.g. a Cape of Good Hope diversion around the Red Sea.")
        elif variants:
            variant = next(iter(variants))
        offline = st.toggle(
            "Use offline/cached data", value=os.environ.get("ENERGY_RISK_OFFLINE") == "1",
            help="Skip live requests and use the latest saved data available on this device.",
        )
        replays = available_replays()
        replay_day = None
        if replays:
            replay_on = st.toggle(
                f"Replay a saved crisis day ({replays[0]})",
                help="Demo mode: score routes from a saved day of GDELT events (Hormuz vessel attacks, Aug 2026) "
                     "instead of live data. Replayed scores are not added to the trend history.",
            )
            if replay_on:
                replay_day = st.selectbox("Replay date", replays) if len(replays) > 1 else replays[0]
                offline = True
        if st.button("Refresh live data", type="primary", disabled=offline):
            st.session_state.refresh_nonce += 1

    route = variants.get(variant) if variants else None
    route_label = f"{start} → {end}" + ("" if variant == DEFAULT_VARIANT else f" ({variant})")

    if route is None:
        st.info("This origin–destination pair is not covered by the fixed heuristic. Choose another supported pair; the dashboard will not invent a route.")
        st.stop()

    if not route:
        st.info(
            f"{route_label} is modeled as an open-ocean corridor with no major chokepoint in this simplified "
            "heuristic, so there is nothing to score for this pair yet — this is a documented gap in the "
            "route table, not an error."
        )
        st.stop()

    st.caption("Chokepoint-modeled route, not real-time vessel tracking.")
    with st.expander("How this route and score are modeled"):
        st.write(route_path_label(start, route, end))
        st.write("The fixed chokepoint rules are an illustrative shortcut, not precise geospatial routing. Each chokepoint score combines 50% GDELT event risk (Goldstein, tone, conflict share), 30% VADER headline sentiment and 20% coverage anomaly; the route score is the highest chokepoint score (weakest link), because one disrupted chokepoint can block the whole route. See the Method tab.")

    try:
        with st.spinner("Checking the latest data source..."):
            if replay_day:
                all_events, event_status = load_replay_events(replay_day)
            else:
                all_events, event_status = load_latest_events(st.session_state.refresh_nonce, offline)
    except LiveDataError:
        st.info("Live data is unavailable and no saved snapshot is available yet. Try again on a working network, or use the bundled snapshot for a Hormuz route.")
        st.stop()

    if event_status["source"] == "replay":
        st.warning(f"**Replay mode:** {event_status['message']} Scores show how this route looked that day, not now.")
    elif event_status["source"] == "live":
        st.caption(f"Live data loaded • {friendly_time(event_status['fetched_at'])}")
    else:
        st.info(f"{event_status['message']} Saved {friendly_time(event_status['fetched_at'])}.")

    result = score_route(route, all_events, event_status, st.session_state.refresh_nonce, offline)

    if result["fallback_notes"]:
        st.info(" ".join(dict.fromkeys(result["fallback_notes"])))
    if result["excluded"]:
        st.caption("Unavailable chokepoints are excluded, not scored as zero: " + " • ".join(result["excluded"]))
    if result["score"] is None:
        st.info("No chokepoint has both usable event and article data for this route yet. The app remains ready to use cached data when a snapshot is available.")
        st.stop()

    successful = result["successful"]
    route_score = result["score"]
    category = result["category"]
    if event_status["source"] == "replay":
        trend_history = load_history(route_label)  # replayed days never enter the live trend
    else:
        trend_history = record_live_observation(route_label, route_score, event_status["fetched_at"], event_status["source"])
    forecast = forecast_next_snapshot(trend_history)

    ctx = RouteContext(
        start=start, end=end, variant=variant, variants=variants, route=route, route_label=route_label,
        all_events=all_events, event_status=event_status, offline=offline, result=result,
        successful=successful, route_score=route_score, category=category,
        trend_history=trend_history, forecast=forecast,
    )
    overview_tab, twin_tab, reserve_tab, orchestrator_tab, evidence_tab, trend_tab, validation_tab, method_tab = st.tabs(
        ["Overview", "Digital Twin", "Strategic Reserve", "Procurement Orchestrator", "Evidence", "Trend", "Validation", "Method"]
    )

    with overview_tab:
        overview.render(ctx)
    with twin_tab:
        scenario = twin.render(ctx)
    with reserve_tab:
        reserve.render(ctx, scenario)
    with orchestrator_tab:
        orchestrator.render(ctx)
    with evidence_tab:
        evidence.render(ctx)
    with trend_tab:
        trend.render(ctx)
    with validation_tab:
        validation.render(ctx)
    with method_tab:
        method.render(ctx)


if __name__ == "__main__":
    main()
