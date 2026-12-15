"""Unit tests for the pure scoring, routing and reserve functions."""

from __future__ import annotations

import math

import numpy as np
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

    def fake_articles(*args):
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



# --- batch 5: signal, calibration, uncertainty, caching (issues #24 #25 #31 #33) ---

def test_conflict_events_raise_event_score():
    """Issue #24: same Goldstein/tone, but conflict-coded events must score higher."""
    from risk_model import conflict_indicator

    assert conflict_indicator(pd.Series([1, 2, 3, 4, None])).tolist()[:4] == [0.0, 0.0, 1.0, 1.0]
    base = {"GoldsteinScale": [2.0], "AvgTone": [-2.0], "NumMentions": [10]}
    cooperative, _ = calculate_current_risk(pd.DataFrame({**base, "QuadClass": [1]}), pd.DataFrame(columns=["sentiment_score"]))
    conflict, _ = calculate_current_risk(pd.DataFrame({**base, "QuadClass": [4]}), pd.DataFrame(columns=["sentiment_score"]))
    assert conflict["event_score"] > cooperative["event_score"] + 20
    assert conflict["conflict_share"] == 1.0


def test_coverage_anomaly_ignores_shifts_common_to_all_chokepoints():
    from risk_model import chokepoint_baseline, coverage_anomalies

    baselines = {key: chokepoint_baseline(key) for key in CHOKEPOINTS}
    assert all(baselines.values())
    total = 100_000
    typical = {key: int(total * math.exp(mean)) for key, (mean, _) in baselines.items()}
    calm = coverage_anomalies(typical, total)
    assert all(score is not None and score < 5 for score in calm.values())
    # Everyone doubles (e.g. a quiet global news day): still no anomaly.
    assert all(score < 5 for score in coverage_anomalies({k: v * 2 for k, v in typical.items()}, total).values())
    # Only Hormuz spikes: Hormuz alone is anomalous.
    spiked = coverage_anomalies({**typical, "hormuz": typical["hormuz"] * 6}, total)
    assert spiked["hormuz"] > 50 and spiked["suez"] < 5
    assert coverage_anomalies(typical, None)["hormuz"] is None


def test_thresholds_come_from_pooled_daily_history():
    from risk_model import daily_history_scores

    scores = daily_history_scores()
    assert scores["chokepoint"].nunique() == len(CHOKEPOINTS) and scores["date"].nunique() >= 20
    medium, high = risk_thresholds()
    assert medium == pytest.approx(round(float(np.percentile(scores["score"].dropna(), 50)), 1))
    assert high == pytest.approx(round(float(np.percentile(scores["score"].dropna(), 85)), 1))


def test_bootstrap_interval_narrows_with_more_data():
    rng = np.random.default_rng(1)

    def sample(n):
        events = pd.DataFrame({
            "GoldsteinScale": rng.uniform(-10, 10, n), "AvgTone": rng.normal(-3, 3, n),
            "NumMentions": rng.integers(1, 20, n), "QuadClass": rng.integers(1, 5, n),
        })
        articles = pd.DataFrame({"sentiment_score": rng.uniform(-1, 1, n)})
        return calculate_current_risk(events, articles, bootstrap=200)[0]

    small, large = sample(5), sample(500)
    assert small["interval"][0] <= small["composite_score"] <= small["interval"][1]
    width = lambda result: result["interval"][1] - result["interval"][0]  # noqa: E731
    assert width(large) < width(small) / 3
    assert small["event_count"] == 5 and large["article_count"] == 500


def test_chokepoint_filtering_is_cached_per_snapshot(monkeypatch):
    route_scoring = pytest.importorskip("route_scoring")
    calls = []
    real = route_scoring.events_for_chokepoint
    monkeypatch.setattr(route_scoring, "events_for_chokepoint", lambda *a: calls.append(a[1].key) or real(*a))
    monkeypatch.setattr(route_scoring, "_cached_articles", lambda *a: (pd.DataFrame(columns=["sentiment_score"]), {"source": "live", "message": ""}))
    route_scoring._FILTER_CACHE.clear()
    route_scoring._ANOMALY_CACHE.clear()
    events = pd.DataFrame([_event(GLOBALEVENTID=i, Actor1CountryCode="IRN") for i in range(5)])
    status = {"source": "live", "fetched_at": "t1"}
    for start, end in [("Persian Gulf", "Europe"), ("Middle East", "Europe"), ("Persian Gulf", "East Asia")]:
        route_scoring.score_route(route_for(start, end), events, status, 0, False, bootstrap=0)
    assert len(calls) == len(set(calls)) == len(CHOKEPOINTS)  # each chokepoint filtered exactly once


def test_top_driving_events_explain_the_score():
    from risk_model import top_driving_events

    events = pd.DataFrame({
        "GoldsteinScale": [-10.0, 7.0, 3.0], "AvgTone": [-8.0, 2.0, 0.0], "NumMentions": [50, 5, 1],
        "QuadClass": [4, 1, 2], "EventRootCode": ["19", "3", "05"], "Actor1Name": ["IRAN", "OMAN", ""],
        "Actor2Name": ["SHIP", "", ""], "SOURCEURL": ["a", "b", "c"],
    })
    _, scored = calculate_current_risk(events, pd.DataFrame(columns=["sentiment_score"]))
    drivers = top_driving_events(scored)
    assert drivers.loc[0, "event_type"] == "Fight" and drivers.loc[0, "actors"] == "IRAN → SHIP"
    assert drivers["contribution"].sum() == pytest.approx(1.0)
    assert drivers.loc[1, "event_type"] == "Express intent to cooperate"


# --- batch 6: validation (issues #26 #27 #28) ---------------------------------

def test_event_study_runs_on_bundled_history():
    from validation import event_study

    study = event_study()
    assert study["days"] == 20 and 0 < study["window_days"] < 20
    for key in ("score", "event_score", "anomaly_score", "conflict_share"):
        assert 0 < study[key]["p_value"] <= 1
    assert 1 <= study["mean_rank"] <= 8


def test_permutation_p_value_detects_a_real_shift():
    from validation import _permutation_p

    values = np.array([10.0] * 10 + [20.0] * 10)
    mask = np.array([False] * 10 + [True] * 10)
    assert _permutation_p(values, mask) < 0.01
    assert _permutation_p(values, ~mask) > 0.9


def test_market_comparison_uses_trading_days_only():
    from validation import market_comparison

    market = market_comparison()
    assert market["n"] >= 10 and set(market["joined"].index) <= set(map(str, market["joined"].index))
    assert -1 <= market["abs_return"]["pearson_r"] <= 1


def test_weight_sensitivity_covers_every_weight_both_ways():
    from validation import SENSITIVITY_WEIGHTS, weight_sensitivity

    table = weight_sensitivity()
    assert len(table) == 2 * len(SENSITIVITY_WEIGHTS)
    assert table["category_agreement"].between(0, 1).all() and (table["mean_daily_rank_correlation"] > 0.5).all()


# --- batch 7: decisions and demo (issues #29 #30 #35 #36 #32) -------------------

def test_transit_times_match_eia_voyage_times():
    """EIA: Persian Gulf -> ARA takes ~19 days via Suez and nearly 35 via the Cape."""
    from routes import CAPE, SUEZ
    from transit import transit_days

    assert transit_days("Persian Gulf", "Europe", SUEZ) == pytest.approx(19, abs=1.5)
    assert transit_days("Persian Gulf", "Europe", CAPE) == pytest.approx(35, abs=2)
    assert transit_days("Europe", "Persian Gulf", CAPE) == pytest.approx(transit_days("Persian Gulf", "Europe", CAPE))
    for (start, end), variants in __import__("routes")._ROUTES.items():
        for label in variants:
            assert 2 < transit_days(start, end, label) < 60


def test_pareto_front():
    from transit import pareto_efficient

    flags = pareto_efficient([30.0, 50.0, 40.0, None, 30.0], [30.0, 20.0, 35.0, 10.0, 31.0])
    assert flags == [True, True, False, None, False]


def test_india_reserve_presets_are_sourced():
    from reserve_optimizer import RESERVE_PRESETS

    assert RESERVE_PRESETS["India SPR, full capacity (9.5 days)"]["days"] == 9.5
    assert RESERVE_PRESETS["India SPR, current fill (~6 days)"]["days"] == pytest.approx(9.5 * 3.372 / 5.33, abs=0.1)
    assert all(preset["source"] for preset in RESERVE_PRESETS.values())


def test_alerts_fire_only_when_category_rises():
    from alerts import evaluate

    previous = {"A → B": "LOW", "C → D": "HIGH", "E → F": "MEDIUM"}
    results = {
        "A → B": {"category": "HIGH", "score": 52.0, "worst_chokepoint": "Strait of Hormuz", "interval": (48.0, 55.0)},
        "C → D": {"category": "MEDIUM", "score": 40.0},
        "E → F": {"category": None, "score": None},
        "G → H": {"category": "HIGH", "score": 60.0},
    }
    messages, state = evaluate(results, previous)
    assert len(messages) == 1 and "LOW → HIGH" in messages[0] and "48.0–55.0" in messages[0]
    assert state == {"A → B": "HIGH", "C → D": "MEDIUM", "E → F": "MEDIUM", "G → H": "HIGH"}


def test_alert_delivery_dry_run_without_credentials(monkeypatch, capsys):
    from alerts import deliver

    for name in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "SMTP_HOST", "ALERT_EMAIL_TO"):
        monkeypatch.delenv(name, raising=False)
    assert deliver([]) == "none"
    assert deliver(["hello"]) == "stdout (dry run)" and "hello" in capsys.readouterr().out
