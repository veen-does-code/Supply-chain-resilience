"""Shared per-route scoring, used by the primary route view, the Procurement
Orchestrator, the alert job and replay mode, so every route is scored the
same way.

Per-snapshot work is cached (issue #33): each chokepoint's events are
filtered once per data snapshot, however many origin × routing options
reuse that chokepoint.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import pandas as pd

from live_gdelt import LiveDataError, events_for_chokepoint, load_articles
from risk_model import BOOTSTRAP_SAMPLES, calculate_current_risk, coverage_anomalies, risk_category
from routes import CHOKEPOINTS, Chokepoint

try:  # Streamlit caching when running inside the app; plain function otherwise (scripts, tests).
    import streamlit as st

    _cache = st.cache_data(ttl=300, show_spinner=False)
except Exception:  # pragma: no cover
    def _cache(function):
        return function

_FILTER_CACHE: OrderedDict[tuple, pd.DataFrame] = OrderedDict()
_ANOMALY_CACHE: OrderedDict[tuple, dict] = OrderedDict()
_CACHE_LIMIT = 64


@_cache
def _cached_articles(chokepoint_key: str, refresh_nonce: int, offline: bool, bundled_only: bool = False) -> tuple[pd.DataFrame, dict[str, str]]:
    return load_articles(CHOKEPOINTS[chokepoint_key], force_offline=offline, bundled_only=bundled_only)


def snapshot_key(all_events: pd.DataFrame, event_status: dict[str, str]) -> tuple:
    return (
        event_status.get("source"), event_status.get("fetched_at"), event_status.get("scope"),
        event_status.get("export_url"), len(all_events),
    )


def _remember(cache: OrderedDict, key: tuple, value):
    cache[key] = value
    while len(cache) > _CACHE_LIMIT:
        cache.popitem(last=False)
    return value


def chokepoint_events(all_events: pd.DataFrame, chokepoint: Chokepoint, event_status: dict[str, str]) -> pd.DataFrame:
    """Events for one chokepoint, filtered once per snapshot."""
    key = (*snapshot_key(all_events, event_status), chokepoint.key)
    if key in _FILTER_CACHE:
        _FILTER_CACHE.move_to_end(key)
        return _FILTER_CACHE[key]
    return _remember(_FILTER_CACHE, key, events_for_chokepoint(all_events, chokepoint, event_status))


def global_event_count(all_events: pd.DataFrame, event_status: dict[str, str]) -> int | None:
    """Size of the global event pool the snapshot was drawn from, or None if unknown.

    The bundled Iran-only snapshot was pre-filtered, so its size says nothing
    about global volume and no coverage anomaly can be computed from it.
    """
    if event_status.get("scope") == "hormuz_only":
        return None
    if event_status.get("global_events"):
        return int(event_status["global_events"])
    return len(all_events) or None


def snapshot_anomalies(all_events: pd.DataFrame, event_status: dict[str, str]) -> dict[str, float | None]:
    """Coverage-anomaly score for every chokepoint in this snapshot (cached)."""
    key = snapshot_key(all_events, event_status)
    if key in _ANOMALY_CACHE:
        return _ANOMALY_CACHE[key]
    counts = {name: len(chokepoint_events(all_events, chokepoint, event_status)) for name, chokepoint in CHOKEPOINTS.items()}
    return _remember(_ANOMALY_CACHE, key, coverage_anomalies(counts, global_event_count(all_events, event_status)))


def score_route(
    route: list[Chokepoint],
    all_events: pd.DataFrame,
    event_status: dict[str, str],
    refresh_nonce: int,
    offline: bool,
    bootstrap: int = BOOTSTRAP_SAMPLES,
) -> dict:
    """Score every chokepoint on a route and combine into a route-level result.

    Returns a dict with:
      score            float | None -- route risk = highest chokepoint composite (weakest link)
      interval         (low, high) | None -- 5-95% bootstrap interval of the route score
      mean_score       float | None -- equal-weight mean, shown for context
      worst_chokepoint str | None -- name of the chokepoint driving `score`
      category         str | None
      successful       list of per-chokepoint result dicts
      excluded         list[str] of human-readable exclusion reasons
      fallback_notes   list[str] of any non-live data source notices
      is_complete      bool -- every modeled chokepoint has a score

    A chokepoint with no usable data is excluded, never scored as zero. With
    partial coverage the route score is a lower bound.
    """
    successful: list[dict] = []
    excluded: list[str] = []
    fallback_notes: list[str] = []
    anomalies = snapshot_anomalies(all_events, event_status)
    replay = event_status.get("source") == "replay"

    for chokepoint in route:
        events = chokepoint_events(all_events, chokepoint, event_status)
        try:
            articles, article_status = _cached_articles(chokepoint.key, refresh_nonce, offline or replay, replay)
        except LiveDataError:
            articles = pd.DataFrame(columns=["sentiment_score"])
            article_status = None

        if events.empty and articles.empty:
            excluded.append(f"{chokepoint.name}: no current event or article data")
            continue
        if article_status is not None and article_status["source"] != "live" and not replay:
            fallback_notes.append(article_status["message"])

        score, scored_events = calculate_current_risk(
            events, articles, anomaly=anomalies.get(chokepoint.key), bootstrap=bootstrap,
            seed=abs(hash(chokepoint.key)) % (2**32),
        )
        if score["composite_score"] is None:
            excluded.append(f"{chokepoint.name}: event/article data had no usable numeric values")
            continue
        parts = [name for name, value in (("events", score["event_score"]), ("articles", score["sentiment_score"]),
                                          ("coverage anomaly", score["anomaly_score"])) if value is not None]
        successful.append({
            "chokepoint": chokepoint,
            "score": score,
            "events": scored_events,
            "articles": articles,
            "data_basis": " + ".join(parts).capitalize(),
        })

    if not successful:
        return {
            "score": None, "interval": None, "mean_score": None, "worst_chokepoint": None, "category": None,
            "successful": [], "excluded": excluded, "fallback_notes": fallback_notes, "is_complete": False,
        }

    worst = max(successful, key=lambda item: item["score"]["composite_score"])
    route_score = worst["score"]["composite_score"]
    mean_score = sum(item["score"]["composite_score"] for item in successful) / len(successful)
    interval = None
    draws = [item["score"]["draws"] for item in successful if item["score"]["draws"] is not None]
    if draws and len(draws) == len(successful):
        route_draws = np.max(np.vstack(draws), axis=0)  # weakest link, draw by draw
        interval = (float(np.percentile(route_draws, 5)), float(np.percentile(route_draws, 95)))
    return {
        "score": route_score,
        "interval": interval,
        "mean_score": mean_score,
        "worst_chokepoint": worst["chokepoint"].name,
        "category": risk_category(route_score),
        "successful": successful,
        "excluded": excluded,
        "fallback_notes": fallback_notes,
        "is_complete": len(successful) == len(route),
    }
