"""Transparent, current-risk scoring for the energy supply-chain dashboard.

Method summary
--------------
* **Event risk** per GDELT event = 40% Goldstein component + 25% tone
  component + 35% conflict indicator (QuadClass 3-4: verbal or material
  conflict), aggregated across events weighted by ``NumMentions``. The
  conflict term (issue #24) matters because Goldstein scores the event
  *type*: during a crisis most coverage is talks and statements, which
  Goldstein reads as cooperative.
* **Sentiment risk** = mean of ``(1 - VADER compound) / 2`` across articles.
* **Coverage anomaly** (issue #24) = how unusual today's share of global GDELT
  events at this chokepoint is, versus the chokepoint's own baseline and net
  of shifts common to all chokepoints that day: 0 at or below its typical
  level, 100 at +3 standard deviations.
* **Composite** = 50% event + 30% sentiment + 20% anomaly. A component with
  no usable data has its weight redistributed (issue #3).
* **Categories** use thresholds calibrated on the pooled daily history of all
  chokepoints (issue #25): MEDIUM from the median, HIGH from the 85th
  percentile. Pooled rather than per-chokepoint, so a chokepoint in a
  months-long crisis is not re-normalised into looking "normal".
* **Uncertainty** (issue #31): a bootstrap over events and articles gives a
  5-95% interval for every score.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import math
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Weights:
    goldstein: float = 0.40
    tone: float = 0.25
    conflict: float = 0.35
    event: float = 0.50
    sentiment: float = 0.30
    anomaly: float = 0.20

    def scaled(self, **factors: float) -> "Weights":
        """Return a copy with some weights multiplied (used by the sensitivity analysis)."""
        return replace(self, **{name: getattr(self, name) * factor for name, factor in factors.items()})


DEFAULT_WEIGHTS = Weights()
# Kept for display code that shows the headline split.
EVENT_WEIGHT = DEFAULT_WEIGHTS.event
SENTIMENT_WEIGHT = DEFAULT_WEIGHTS.sentiment
ANOMALY_WEIGHT = DEFAULT_WEIGHTS.anomaly

CONFLICT_QUADCLASSES = (3, 4)
# AvgTone sits almost entirely within about -10..+10, so a logistic curve
# (scale 3) spreads the values that occur without clipping (issue #6).
TONE_SCALE = 3.0
ANOMALY_FULL_SCALE_Z = 3.0
MINIMUM_SIGMA = 0.15

DATA_DIRECTORY = Path(__file__).with_name("data")
DAILY_HISTORY_FILE = DATA_DIRECTORY / "chokepoint_daily.csv"
LEGACY_HISTORY_FILE = Path(__file__).with_name("historical_events.csv")
MEDIUM_PERCENTILE = 50
HIGH_PERCENTILE = 85
FALLBACK_THRESHOLDS = (40.0, 50.0)
BOOTSTRAP_SAMPLES = 200


def normalise_goldstein(values: pd.Series) -> pd.Series:
    """Map Goldstein's -10 (most conflict) .. +10 (most cooperation) to risk 1..0."""
    return ((10 - pd.to_numeric(values, errors="coerce")) / 20).clip(0, 1)


def normalise_tone(values: pd.Series) -> pd.Series:
    """Logistic map of AvgTone to risk 0..1: 0 -> 0.5, -3 -> 0.73, -10 -> 0.97."""
    tone = pd.to_numeric(values, errors="coerce")
    return 1 / (1 + np.exp(tone / TONE_SCALE))


def conflict_indicator(quadclass: pd.Series) -> pd.Series:
    """1.0 for verbal/material conflict (QuadClass 3 or 4), 0.0 otherwise, NaN if unknown."""
    quad = pd.to_numeric(quadclass, errors="coerce")
    return quad.isin(CONFLICT_QUADCLASSES).astype(float).where(quad.notna())


def combine_event_components(goldstein_risk, tone_risk, conflict, weights: Weights = DEFAULT_WEIGHTS):
    """Weighted event risk 0..1; a missing conflict value renormalises that row's weights."""
    conflict_series = pd.Series(conflict, dtype=float) if not isinstance(conflict, pd.Series) else conflict.astype(float)
    has_conflict = conflict_series.notna().astype(float)
    numerator = weights.goldstein * goldstein_risk + weights.tone * tone_risk + weights.conflict * conflict_series.fillna(0)
    denominator = weights.goldstein + weights.tone + weights.conflict * has_conflict
    return numerator / denominator


def event_risk(goldstein: pd.Series, tone: pd.Series, quadclass: pd.Series | None = None,
               weights: Weights = DEFAULT_WEIGHTS) -> pd.Series:
    """Per-event (or per-day) event risk on 0..1."""
    conflict = conflict_indicator(quadclass) if quadclass is not None else pd.Series(np.nan, index=goldstein.index)
    return combine_event_components(normalise_goldstein(goldstein), normalise_tone(tone), conflict, weights)


# --- history, baselines and calibration ---------------------------------------

@lru_cache(maxsize=1)
def daily_history() -> pd.DataFrame:
    """Per-chokepoint daily history built by scripts/build_history.py (empty if absent)."""
    try:
        history = pd.read_csv(DAILY_HISTORY_FILE, dtype={"chokepoint": str, "date": str})
    except (OSError, pd.errors.ParserError, ValueError):
        return pd.DataFrame()
    history = history[(history["events"] > 0) & (history["global_events"] > 0)].copy()
    history["log_share"] = np.log(history["events"] / history["global_events"])
    return history


@lru_cache(maxsize=None)
def chokepoint_baseline(chokepoint_key: str) -> tuple[float, float] | None:
    """(mean, sd) of the chokepoint's log share of global events, or None without history."""
    history = daily_history()
    if history.empty:
        return None
    values = history.loc[history["chokepoint"] == chokepoint_key, "log_share"]
    if len(values) < 5:
        return None
    return float(values.mean()), max(MINIMUM_SIGMA, float(values.std(ddof=1)))


def _z_to_score(z: float) -> float:
    return 100.0 * min(max(z, 0.0), ANOMALY_FULL_SCALE_Z) / ANOMALY_FULL_SCALE_Z


def coverage_anomalies(counts: dict[str, int], global_events: int | None) -> dict[str, float | None]:
    """Coverage-anomaly score (0..100) for every chokepoint in ``counts``.

    z = how far today's log share of global events is above the chokepoint's
    own baseline, minus the median z across chokepoints. Subtracting the
    median removes shifts that hit every chokepoint at once (e.g. global
    GDELT volume roughly halves at weekends), so the score measures how much
    *this* chokepoint stands out. 0 at or below normal, 100 at +3 SD.
    """
    if not global_events:
        return {key: None for key in counts}
    deviation: dict[str, float] = {}
    for key, count in counts.items():
        baseline = chokepoint_baseline(key)
        if baseline is None or count <= 0:
            continue
        deviation[key] = math.log(count / global_events) - baseline[0]
    # The common shift is removed in log units, so a uniform multiplicative
    # change (every chokepoint x2) cancels exactly before scaling by each SD.
    shift = float(np.median(list(deviation.values()))) if len(deviation) >= 3 else 0.0
    return {
        key: (_z_to_score((deviation[key] - shift) / chokepoint_baseline(key)[1]) if key in deviation else None)
        for key in counts
    }


def _combine(parts: list[tuple[float, float | None]]) -> float | None:
    available = [(weight, value) for weight, value in parts if value is not None and math.isfinite(value)]
    if not available:
        return None
    total = sum(weight for weight, _ in available)
    return max(0.0, min(100.0, sum(weight * value for weight, value in available) / total))


@lru_cache(maxsize=32)
def daily_history_scores(weights: Weights = DEFAULT_WEIGHTS) -> pd.DataFrame:
    """Historical daily score per chokepoint, built the same way as the live score.

    History has no article sentiment, so the historical score combines event
    risk and coverage anomaly only (sentiment's weight is redistributed).
    """
    history = daily_history()
    if history.empty:
        return pd.DataFrame()
    frame = history.copy()
    frame["event_score"] = 100 * combine_event_components(
        frame["goldstein_risk"], frame["tone_risk"], frame["conflict_share"], weights
    )
    stats = frame.groupby("chokepoint")["log_share"].agg(["mean", "std"])
    stats["std"] = stats["std"].fillna(MINIMUM_SIGMA).clip(lower=MINIMUM_SIGMA)
    deviation = frame["log_share"] - frame["chokepoint"].map(stats["mean"])
    deviation = deviation - deviation.groupby(frame["date"]).transform("median")  # same adjustment as live
    z = deviation / frame["chokepoint"].map(stats["std"])
    frame["anomaly_z"] = z
    frame["anomaly_score"] = 100 * z.clip(0, ANOMALY_FULL_SCALE_Z) / ANOMALY_FULL_SCALE_Z
    frame["score"] = [
        _combine([(weights.event, event), (weights.anomaly, anomaly)])
        for event, anomaly in zip(frame["event_score"], frame["anomaly_score"])
    ]
    return frame


def _legacy_thresholds() -> tuple[float, float]:
    try:
        legacy = pd.read_csv(LEGACY_HISTORY_FILE)
        series = (100 * event_risk(legacy["avg_goldstein"], legacy["avg_tone"])).dropna()
    except (OSError, KeyError, ValueError, pd.errors.ParserError):
        return FALLBACK_THRESHOLDS
    if len(series) < 20:
        return FALLBACK_THRESHOLDS
    medium, high = np.percentile(series, [MEDIUM_PERCENTILE, HIGH_PERCENTILE])
    return round(float(medium), 1), round(float(high), 1)


@lru_cache(maxsize=32)
def risk_thresholds(weights: Weights = DEFAULT_WEIGHTS) -> tuple[float, float]:
    """(MEDIUM, HIGH) cut-offs from the pooled daily history of all chokepoints."""
    scores = daily_history_scores(weights)
    if scores.empty or scores["score"].notna().sum() < 20:
        return _legacy_thresholds()
    medium, high = np.percentile(scores["score"].dropna(), [MEDIUM_PERCENTILE, HIGH_PERCENTILE])
    return round(float(medium), 1), round(float(high), 1)


def risk_category(score: float, weights: Weights = DEFAULT_WEIGHTS) -> str:
    """LOW below the pooled historical median, HIGH at/above its 85th percentile."""
    medium, high = risk_thresholds(weights)
    if score < medium:
        return "LOW"
    if score < high:
        return "MEDIUM"
    return "HIGH"


# --- live scoring ----------------------------------------------------------------

def _weighted_event_score(risk: np.ndarray, mentions: np.ndarray) -> float | None:
    if len(risk) == 0:
        return None
    if mentions.sum() > 0:
        return float((risk * mentions).sum() / mentions.sum() * 100)
    return float(risk.mean() * 100)


def calculate_current_risk(
    events: pd.DataFrame,
    articles: pd.DataFrame,
    anomaly: float | None = None,
    weights: Weights = DEFAULT_WEIGHTS,
    bootstrap: int = 0,
    seed: int = 0,
) -> tuple[dict, pd.DataFrame]:
    """Score one chokepoint.

    Component scores are ``None`` when that source has no usable data, and the
    composite renormalises over the rest (``None`` only if nothing is usable).
    With ``bootstrap > 0`` the result also carries ``draws`` (bootstrap
    composites) and a 5-95% ``interval``.
    """
    event_data = events.copy()
    for column in ("GoldsteinScale", "AvgTone", "NumMentions", "QuadClass"):
        if column not in event_data:
            event_data[column] = pd.Series(np.nan, index=event_data.index, dtype=float)
    event_data["goldstein_risk_component"] = normalise_goldstein(event_data["GoldsteinScale"])
    event_data["tone_risk"] = normalise_tone(event_data["AvgTone"])
    event_data["conflict"] = conflict_indicator(event_data["QuadClass"])
    event_data["event_risk"] = combine_event_components(
        event_data["goldstein_risk_component"], event_data["tone_risk"], event_data["conflict"], weights
    )

    valid = event_data.dropna(subset=["event_risk"])
    risk = valid["event_risk"].to_numpy(dtype=float)
    mentions = (
        pd.to_numeric(valid["NumMentions"], errors="coerce").replace([np.inf, -np.inf], np.nan)
        .fillna(0).clip(lower=0).to_numpy(dtype=float)
    )
    event_score = _weighted_event_score(risk, mentions)
    conflict_values = valid["conflict"].to_numpy(dtype=float)
    known = ~np.isnan(conflict_values)
    conflict_share = (
        float((conflict_values[known] * mentions[known]).sum() / mentions[known].sum())
        if known.any() and mentions[known].sum() > 0 else (float(conflict_values[known].mean()) if known.any() else None)
    )

    article_scores = (
        pd.to_numeric(articles["sentiment_score"], errors="coerce") if "sentiment_score" in articles
        else pd.Series(dtype=float)
    )
    sentiment_values = ((1 - article_scores) / 2).replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    sentiment_score = float(sentiment_values.mean() * 100) if len(sentiment_values) else None

    clamp = lambda value: None if value is None or not math.isfinite(value) else max(0.0, min(100.0, value))  # noqa: E731
    event_score, sentiment_score, anomaly = clamp(event_score), clamp(sentiment_score), clamp(anomaly)
    composite = _combine([(weights.event, event_score), (weights.sentiment, sentiment_score), (weights.anomaly, anomaly)])

    result = {
        "event_score": event_score,
        "sentiment_score": sentiment_score,
        "anomaly_score": anomaly,
        "conflict_share": conflict_share,
        "composite_score": composite,
        "category": None if composite is None else risk_category(composite, weights),
        "event_count": int(len(risk)),
        "article_count": int(len(sentiment_values)),
        "interval": None,
        "draws": None,
    }

    if bootstrap and composite is not None:
        rng = np.random.default_rng(seed)
        draws = np.empty(bootstrap)
        for index in range(bootstrap):
            event_draw = None
            if len(risk):
                pick = rng.integers(0, len(risk), len(risk))
                event_draw = _weighted_event_score(risk[pick], mentions[pick])
            sentiment_draw = None
            if len(sentiment_values):
                sentiment_draw = float(sentiment_values[rng.integers(0, len(sentiment_values), len(sentiment_values))].mean() * 100)
            draws[index] = _combine([
                (weights.event, clamp(event_draw)), (weights.sentiment, clamp(sentiment_draw)), (weights.anomaly, anomaly),
            ])
        result["draws"] = draws
        result["interval"] = (float(np.percentile(draws, 5)), float(np.percentile(draws, 95)))

    return result, event_data


# --- evidence (issue #34) ------------------------------------------------------

CAMEO_ROOTS = {
    "01": "Make public statement", "02": "Appeal", "03": "Express intent to cooperate", "04": "Consult",
    "05": "Diplomatic cooperation", "06": "Material cooperation", "07": "Provide aid", "08": "Yield",
    "09": "Investigate", "10": "Demand", "11": "Disapprove", "12": "Reject", "13": "Threaten",
    "14": "Protest", "15": "Exhibit force posture", "16": "Reduce relations", "17": "Coerce",
    "18": "Assault", "19": "Fight", "20": "Unconventional mass violence",
}


def top_driving_events(scored_events: pd.DataFrame, limit: int = 10) -> pd.DataFrame:
    """Events with the largest share of the mention-weighted event score.

    ``contribution`` is each event's share (0..1) of the chokepoint's
    mention-weighted event-risk total, so the rows explain the score.
    """
    if scored_events.empty or "event_risk" not in scored_events:
        return pd.DataFrame()
    frame = scored_events.dropna(subset=["event_risk"]).copy()
    mentions = pd.to_numeric(frame.get("NumMentions"), errors="coerce").fillna(0).clip(lower=0)
    weight = mentions if mentions.sum() > 0 else pd.Series(1.0, index=frame.index)
    frame["contribution"] = frame["event_risk"] * weight / float((frame["event_risk"] * weight).sum() or 1)
    root = frame.get("EventRootCode", pd.Series("", index=frame.index)).astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(2)
    frame["event_type"] = root.map(CAMEO_ROOTS).fillna("Other")
    frame["actors"] = (
        frame.get("Actor1Name", pd.Series("", index=frame.index)).fillna("").astype(str) + " → "
        + frame.get("Actor2Name", pd.Series("", index=frame.index)).fillna("").astype(str)
    ).str.strip(" →")
    columns = ["contribution", "event_type", "actors", "QuadClass", "GoldsteinScale", "AvgTone", "NumMentions", "SOURCEURL"]
    return frame.sort_values("contribution", ascending=False).head(limit).reindex(columns=columns).reset_index(drop=True)
