"""Unit tests for the pure scoring, routing and reserve functions."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from reserve_optimizer import optimise_reserve_drawdown
from risk_model import calculate_current_risk, normalise_goldstein, risk_category
from routes import CHOKEPOINTS, alternative_origins, route_for


# --- risk_model -------------------------------------------------------------

@pytest.mark.parametrize("score, expected", [(0, "LOW"), (24.99, "LOW"), (25, "MEDIUM"), (49.99, "MEDIUM"), (50, "HIGH"), (100, "HIGH")])
def test_risk_category_boundaries(score, expected):
    assert risk_category(score) == expected


def test_goldstein_normalisation_endpoints():
    values = normalise_goldstein(pd.Series([-10, 0, 10]))
    assert values.tolist() == [1.0, 0.5, 0.0]


def test_current_risk_is_finite_with_empty_inputs():
    events = pd.DataFrame(columns=["GoldsteinScale", "AvgTone", "NumMentions"])
    articles = pd.DataFrame(columns=["sentiment_score"])
    result, _ = calculate_current_risk(events, articles)
    assert math.isfinite(result["composite_score"])
    assert 0 <= result["composite_score"] <= 100


def test_conflict_scores_higher_than_cooperation():
    articles = pd.DataFrame({"sentiment_score": [0.0]})
    conflict = pd.DataFrame({"GoldsteinScale": [-10], "AvgTone": [-8], "NumMentions": [10]})
    cooperation = pd.DataFrame({"GoldsteinScale": [7], "AvgTone": [3], "NumMentions": [10]})
    high, _ = calculate_current_risk(conflict, articles)
    low, _ = calculate_current_risk(cooperation, articles)
    assert high["composite_score"] > low["composite_score"]


# --- routes -----------------------------------------------------------------

def test_reversed_pair_reverses_chokepoint_order():
    forward = [c.key for c in route_for("Persian Gulf", "Europe")]
    backward = [c.key for c in route_for("Europe", "Persian Gulf")]
    assert backward == list(reversed(forward))


def test_unsupported_pair_and_open_ocean_are_distinct():
    assert route_for("West Africa", "East Asia") is None
    assert route_for("East Asia", "North America West Coast") == []
    assert route_for("Europe", "Europe") is None


def test_alternative_origins_have_routes_and_exclude_inputs():
    origins = alternative_origins("Europe", "Persian Gulf")
    assert "Persian Gulf" not in origins and "Europe" not in origins
    assert all(route_for(origin, "Europe") is not None for origin in origins)


def test_route_rules_reference_known_chokepoints():
    from routes import _ROUTE_RULES

    for keys in _ROUTE_RULES.values():
        assert set(keys) <= set(CHOKEPOINTS)


# --- reserve_optimizer ------------------------------------------------------

def test_reserve_never_breaches_safety_floor():
    schedule, result = optimise_reserve_drawdown(projected_risk=100, reserve_days=25, safety_floor_days=20, horizon_days=30)
    assert schedule["Reserve remaining (days)"].min() >= 20 - 1e-9
    assert result["uncovered_gap"] > 0


def test_low_risk_needs_no_drawdown():
    _, result = optimise_reserve_drawdown(projected_risk=10, reserve_days=60, safety_floor_days=20, horizon_days=14)
    assert result["total_drawdown"] == 0
    assert result["uncovered_gap"] == 0


# --- live_gdelt column mapping (regression test for issue #1) ---------------

def test_gdelt2_column_positions():
    live_gdelt = pytest.importorskip("live_gdelt")
    mapping = dict(zip(live_gdelt.EVENT_COLUMNS, live_gdelt.EVENT_USECOLS))
    assert mapping["SOURCEURL"] == 60
    assert mapping["ActionGeo_Lat"] == 56
    assert mapping["ActionGeo_Long"] == 57
    assert len(live_gdelt.EVENT_COLUMNS) == len(live_gdelt.EVENT_USECOLS)
