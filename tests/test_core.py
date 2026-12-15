"""Unit tests for the pure scoring, routing and reserve functions."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from reserve_optimizer import optimise_reserve_drawdown, supply_gap_profile
from ml_forecast import backtest, forecast_next_snapshot, historical_series, selected_method
from risk_model import calculate_current_risk, normalise_goldstein, normalise_tone, risk_category, risk_thresholds
from routes import CHOKEPOINTS, alternative_origins, route_for


# --- risk_model -------------------------------------------------------------

def test_thresholds_are_calibrated_and_ordered():
    medium, high = risk_thresholds()
    assert 0 < medium < high < 100
    assert len(historical_series()) > 20


def test_risk_category_boundaries():
    medium, high = risk_thresholds()
    assert risk_category(medium - 0.01) == "LOW"
    assert risk_category(medium) == "MEDIUM"
    assert risk_category(high - 0.01) == "MEDIUM"
    assert risk_category(high) == "HIGH"


def test_tone_is_monotonic_and_uses_realistic_range():
    tone = normalise_tone(pd.Series([-40, -10, -3, 0, 3]))
    assert tone.is_monotonic_decreasing and tone.iloc[0] > tone.iloc[1]
    assert tone.iloc[3] == pytest.approx(0.5)
    # Realistic tones (-10..+10) should span most of the 0..1 range (issue #6).
    span = normalise_tone(pd.Series([-10, 10]))
    assert span.iloc[0] - span.iloc[1] > 0.9


def test_goldstein_normalisation_endpoints():
    values = normalise_goldstein(pd.Series([-10, 0, 10]))
    assert values.tolist() == [1.0, 0.5, 0.0]


def test_no_usable_data_gives_no_score():
    events = pd.DataFrame(columns=["GoldsteinScale", "AvgTone", "NumMentions"])
    articles = pd.DataFrame(columns=["sentiment_score"])
    result, _ = calculate_current_risk(events, articles)
    assert result["composite_score"] is None and result["category"] is None


def test_missing_source_weight_is_redistributed():
    """Issue #3: a missing component must not be replaced by a neutral 50."""
    events = pd.DataFrame({"GoldsteinScale": [8], "AvgTone": [4], "NumMentions": [5]})
    result, _ = calculate_current_risk(events, pd.DataFrame(columns=["sentiment_score"]))
    assert result["sentiment_score"] is None
    assert result["composite_score"] == pytest.approx(result["event_score"])
    assert math.isfinite(result["composite_score"])


def test_conflict_scores_higher_than_cooperation():
    articles = pd.DataFrame({"sentiment_score": [0.0]})
    conflict = pd.DataFrame({"GoldsteinScale": [-10], "AvgTone": [-8], "NumMentions": [10]})
    cooperation = pd.DataFrame({"GoldsteinScale": [7], "AvgTone": [3], "NumMentions": [10]})
    high, _ = calculate_current_risk(conflict, articles)
    low, _ = calculate_current_risk(cooperation, articles)
    assert high["composite_score"] > low["composite_score"]


# --- forecast ---------------------------------------------------------------

def test_deployed_forecast_method_beats_or_equals_persistence():
    name, scores = selected_method()
    assert scores[name] <= scores["Persistence (next = current)"]


def test_forecast_needs_three_observations_and_stays_in_range():
    assert forecast_next_snapshot(pd.DataFrame({"risk_score": [60, 61]})) is None
    result = forecast_next_snapshot(pd.DataFrame({"risk_score": [60, 65, 70]}))
    assert 0 <= result["predicted_score"] <= 100 and result["method"]


def test_backtest_reports_every_method():
    scores = backtest(pd.Series(range(30), dtype=float))
    assert len(scores) == 3 and all(math.isfinite(v) for v in scores.values())


# --- routes -----------------------------------------------------------------

def test_reversed_pair_reverses_chokepoint_order():
    forward = [c.key for c in route_for("Persian Gulf", "Europe")]
    backward = [c.key for c in route_for("Europe", "Persian Gulf")]
    assert backward == list(reversed(forward))


def test_unsupported_pair_and_open_ocean_are_distinct():
    assert route_for("West Africa", "Panama") is None
    assert route_for("South Asia", "East Asia") is None
    assert route_for("East Asia", "North America West Coast") == []
    assert route_for("Europe", "Europe") is None


def test_alternative_origins_have_routes_and_exclude_inputs():
    origins = alternative_origins("Europe", "Persian Gulf")
    assert "Persian Gulf" not in origins and "Europe" not in origins
    assert all(route_for(origin, "Europe") is not None for origin in origins)


def test_route_rules_reference_known_chokepoints():
    from routes import _ROUTES

    for variants in _ROUTES.values():
        assert variants
        for keys in variants.values():
            assert set(keys) <= set(CHOKEPOINTS)


def test_cape_variant_avoids_red_sea_and_reverses():
    from routes import CAPE, SUEZ, route_variants

    variants = route_variants("Persian Gulf", "Europe")
    assert list(variants) == [SUEZ, CAPE]
    cape_keys = [c.key for c in variants[CAPE]]
    assert "suez" not in cape_keys and "bab_el_mandeb" not in cape_keys and "cape_good_hope" in cape_keys
    reverse = route_variants("Europe", "Persian Gulf")
    assert [c.key for c in reverse[CAPE]] == list(reversed(cape_keys))
    assert route_for("Persian Gulf", "Europe", CAPE) == variants[CAPE]
    assert route_for("Persian Gulf", "Europe", "No such variant") is None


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


# --- route aggregation (issue #7) -------------------------------------------

def test_route_score_is_weakest_link(monkeypatch):
    route_scoring = pytest.importorskip("route_scoring")

    def fake_articles(key, nonce, offline):
        return pd.DataFrame(columns=["sentiment_score"]), {"source": "live", "message": ""}

    monkeypatch.setattr(route_scoring, "_cached_articles", fake_articles)
    events = pd.DataFrame({
        "Actor1CountryCode": ["IRN", "MYS"], "Actor2CountryCode": [None, None],
        "Actor1Name": ["", ""], "Actor2Name": ["", ""],
        "GoldsteinScale": [-10, 7], "AvgTone": [-8, 3], "NumMentions": [10, 10],
    })
    route = route_for("Persian Gulf", "East Asia")
    result = route_scoring.score_route(route, events, {"source": "live"}, 0, False)
    composites = [item["score"]["composite_score"] for item in result["successful"]]
    assert result["score"] == pytest.approx(max(composites))
    assert result["mean_score"] < result["score"]
    assert result["worst_chokepoint"] == "Strait of Hormuz"


# --- data pipeline (issues #2, #8, #9, #10) -----------------------------------

def _event(**overrides):
    row = {
        "GLOBALEVENTID": 1, "Actor1Name": "", "Actor1CountryCode": None, "Actor2Name": "", "Actor2CountryCode": None,
        "GoldsteinScale": -5.0, "AvgTone": -3.0, "NumMentions": 5,
        "ActionGeo_Type": None, "ActionGeo_CountryCode": None, "ActionGeo_Lat": None, "ActionGeo_Long": None,
    }
    row.update(overrides)
    return row


def test_filter_events_uses_location_before_actor_nationality():
    live_gdelt = pytest.importorskip("live_gdelt")
    from routes import CHOKEPOINTS

    events = pd.DataFrame([
        _event(GLOBALEVENTID=1, ActionGeo_Type=4, ActionGeo_Lat=27.18, ActionGeo_Long=56.27),          # Bandar Abbas: near Hormuz
        _event(GLOBALEVENTID=2, ActionGeo_Type=4, ActionGeo_Lat=35.69, ActionGeo_Long=51.39,
               Actor1CountryCode="IRN"),                                                              # Tehran: Iranian actor, far away
        _event(GLOBALEVENTID=3, ActionGeo_Type=1, ActionGeo_CountryCode="MU",
               ActionGeo_Lat=21.0, ActionGeo_Long=57.0),                                              # Oman, country-level
        _event(GLOBALEVENTID=4, Actor2CountryCode="ARE"),                                             # no location: actor fallback
        _event(GLOBALEVENTID=5, ActionGeo_Type=4, ActionGeo_Lat=30.04, ActionGeo_Long=31.24),          # Cairo
    ])
    hormuz = live_gdelt.filter_events(events, CHOKEPOINTS["hormuz"])
    assert sorted(hormuz["GLOBALEVENTID"]) == [1, 3, 4]
    suez = live_gdelt.filter_events(events, CHOKEPOINTS["suez"])
    assert suez.empty  # Cairo is outside the 100 km Suez radius


def test_hormuz_only_snapshot_is_filtered_then_scoped():
    live_gdelt = pytest.importorskip("live_gdelt")
    from routes import CHOKEPOINTS

    events = pd.DataFrame([_event(GLOBALEVENTID=1, Actor1CountryCode="IRN"), _event(GLOBALEVENTID=2, Actor1CountryCode="FRA")])
    status = {"scope": "hormuz_only"}
    assert live_gdelt.events_for_chokepoint(events, CHOKEPOINTS["hormuz"], status)["GLOBALEVENTID"].tolist() == [1]
    assert live_gdelt.events_for_chokepoint(events, CHOKEPOINTS["suez"], status).empty


def test_window_export_urls_cover_24_hours():
    live_gdelt = pytest.importorskip("live_gdelt")
    urls = live_gdelt.window_export_urls("https://data.gdeltproject.org/gdeltv2/20261215000000.export.CSV.zip", hours=24)
    assert len(urls) == 96
    assert urls[1].endswith("20261214234500.export.CSV.zip")
    assert urls[-1].endswith("20261214001500.export.CSV.zip")


def test_fetch_live_events_skips_missing_intervals_and_dedupes(monkeypatch):
    live_gdelt = pytest.importorskip("live_gdelt")
    latest = "https://data.gdeltproject.org/gdeltv2/20261215000000.export.CSV.zip"
    frame = pd.DataFrame([_event(GLOBALEVENTID=7)])
    monkeypatch.setattr(live_gdelt, "_latest_event_export_url", lambda session: latest)
    monkeypatch.setattr(live_gdelt, "_load_export", lambda session, url: None if url.endswith("234500.export.CSV.zip") else frame)
    monkeypatch.setattr(live_gdelt, "_prune_export_cache", lambda keep: None)
    events, url, files = live_gdelt._fetch_live_events(hours=1)
    assert url == latest and files == 3 and len(events) == 1


def test_article_relevance_dedupe_and_domain_lexicon():
    live_gdelt = pytest.importorskip("live_gdelt")
    from routes import CHOKEPOINTS

    articles = pd.DataFrame({"title": [
        "Govt hikes petrol by Rs5 for Aug 18",
        "Strait of Hormuz shipping near standstill after vessel attacks",
        "Strait of Hormuz shipping near standstill after vessel attacks - Breaking News",
        "Hormuz traffic slows amid blockade",
    ]})
    scored = live_gdelt.score_articles(articles, CHOKEPOINTS["hormuz"])
    assert len(scored) == 2
    assert (scored["sentiment_score"] < -0.3).all()


def test_load_export_parses_gdelt2_zip_and_caches(monkeypatch, tmp_path):
    import io
    import zipfile

    live_gdelt = pytest.importorskip("live_gdelt")
    row = [""] * 61
    row[0], row[30], row[31], row[34] = "99", "-4", "3", "-2.5"
    row[51], row[53], row[56], row[57], row[60] = "4", "IR", "27.18", "56.27", "https://example.com/story"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("20261215000000.export.CSV", "\t".join(row) + "\n")

    class FakeResponse:
        status_code = 200
        content = buffer.getvalue()

        def raise_for_status(self):
            pass

    calls = []
    monkeypatch.setattr(live_gdelt, "EXPORT_CACHE_DIRECTORY", tmp_path)
    monkeypatch.setattr(live_gdelt, "_request", lambda session, url: calls.append(url) or FakeResponse())
    url = "https://data.gdeltproject.org/gdeltv2/20261215000000.export.CSV.zip"
    first = live_gdelt._load_export(None, url)
    second = live_gdelt._load_export(None, url)
    assert len(calls) == 1  # second load came from the disk cache
    assert first.loc[0, "SOURCEURL"] == "https://example.com/story"
    assert first.loc[0, "ActionGeo_Long"] == pytest.approx(56.27)
    assert second.equals(first)



# --- reserve LP (issue #13) and digital twin (issue #14) -----------------------

def test_reserve_lp_respects_release_limit_and_beats_greedy_on_worst_day():
    gap = supply_gap_profile(100, 14)
    usable = 2.0
    schedule, result = optimise_reserve_drawdown(100, reserve_days=22, safety_floor_days=20, horizon_days=14, max_release_fraction=0.3)
    assert result["optimal"]
    assert schedule["Recommended reserve drawdown (days)"].max() <= 0.3 + 1e-9
    assert result["total_drawdown"] == pytest.approx(usable, abs=1e-6)
    # Greedy baseline: spend as fast as allowed from day 1.
    remaining, greedy_uncovered = usable, []
    for day_gap in gap:
        take = min(day_gap, 0.3, remaining)
        remaining -= take
        greedy_uncovered.append(day_gap - take)
    assert result["worst_day_uncovered_percent"] < max(greedy_uncovered) * 100


def test_twin_delay_uses_sourced_profiles():
    from digital_twin import run_scenario

    suez = run_scenario(50, {"suez": 60}, "suez", 100)
    assert suez["estimated_delay_days"] == pytest.approx(14.0) and "Cape" in suez["bypass"]
    hormuz = run_scenario(50, {"hormuz": 60}, "hormuz", 100)
    assert hormuz["estimated_delay_days"] is None and "pipeline" in hormuz["bypass"].lower()
    baseline = run_scenario(50, {}, None, 0)
    assert baseline["estimated_delay_days"] == 0 and baseline["projected_risk"] == 50


# --- persistent history (issue #17) -------------------------------------------

def test_history_persists_and_ignores_duplicate_snapshots(tmp_path):
    from history_store import load_history, record_observation

    db = tmp_path / "history.sqlite"
    record_observation("A → B", "2026-12-15T05:00:00+00:00", 61.0, "live", path=db)
    record_observation("A → B", "2026-12-15T05:00:00+00:00", 99.0, "live", path=db)  # same snapshot: ignored
    record_observation("A → B", "2026-12-15T05:15:00+00:00", 63.5, "live", path=db)
    record_observation("C → D", "2026-12-15T05:15:00+00:00", 40.0, "cache", path=db)
    history = load_history("A → B", path=db)
    assert history["risk_score"].tolist() == [61.0, 63.5]
    assert load_history("missing", path=db).empty
