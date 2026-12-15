"""Transparent, current-risk scoring for the energy supply-chain dashboard.

The model calculates and explains CURRENT risk. The experimental
next-snapshot forecast lives in ``ml_forecast.py`` and is kept separate.

Method summary
--------------
* Event risk per GDELT event = 60% Goldstein component + 40% tone component,
  aggregated across events weighted by ``NumMentions``.
* Sentiment risk = mean of ``(1 - VADER compound) / 2`` across articles.
* Chokepoint composite = 60% event risk + 40% sentiment risk. If one source
  has no usable data, its weight is redistributed to the other source
  instead of substituting a made-up neutral value (issue #3).
* Categories use thresholds calibrated from the bundled historical daily
  series (issue #11), not fixed 25/50 cut-offs.
"""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path

import numpy as np
import pandas as pd


EVENT_WEIGHT = 0.60
SENTIMENT_WEIGHT = 0.40
GOLDSTEIN_WEIGHT = 0.60
TONE_WEIGHT = 0.40

# AvgTone is defined on -100..+100, but real GDELT event tone sits almost
# entirely within about -10..+10 (the bundled snapshot spans -17..+7.7).
# Scaling linearly over +/-100 squashed every real value into ~0.46..0.59
# risk, so tone barely moved the score (issue #6). A logistic curve keeps the
# mapping smooth and strictly monotonic (no clipping, so -40 still scores
# higher than -10) while spreading the values that actually occur.
TONE_SCALE = 3.0

HISTORY_FILE = Path(__file__).with_name("historical_events.csv")
MEDIUM_PERCENTILE = 50
HIGH_PERCENTILE = 85
FALLBACK_THRESHOLDS = (55.0, 65.0)


def normalise_goldstein(values: pd.Series) -> pd.Series:
    """Map Goldstein's -10 (most conflict) .. +10 (most cooperation) to risk 1..0."""
    return ((10 - pd.to_numeric(values, errors="coerce")) / 20).clip(0, 1)


def normalise_tone(values: pd.Series) -> pd.Series:
    """Map AvgTone to risk 0..1 with a logistic curve centred on neutral tone.

    0 tone -> 0.5; -3 -> 0.73; -10 -> 0.97; +3 -> 0.27. Monotonic over the
    full -100..+100 range, so distinct values never collapse together.
    """
    tone = pd.to_numeric(values, errors="coerce")
    return 1 / (1 + np.exp(tone / TONE_SCALE))


def event_risk(goldstein: pd.Series, tone: pd.Series) -> pd.Series:
    """Per-event (or per-day) event risk on 0..1."""
    return GOLDSTEIN_WEIGHT * normalise_goldstein(goldstein) + TONE_WEIGHT * normalise_tone(tone)


@lru_cache(maxsize=1)
def risk_thresholds() -> tuple[float, float]:
    """Return (MEDIUM, HIGH) cut-offs calibrated from historical daily event risk.

    MEDIUM starts at the historical median and HIGH at the 85th percentile, so
    HIGH means "unusually high compared with the recorded baseline" rather
    than an arbitrary number. Falls back to FALLBACK_THRESHOLDS if the history
    file is missing or unreadable.
    """
    try:
        history = pd.read_csv(HISTORY_FILE)
        series = (100 * event_risk(history["avg_goldstein"], history["avg_tone"])).dropna()
    except (OSError, KeyError, ValueError, pd.errors.ParserError):
        return FALLBACK_THRESHOLDS
    if len(series) < 20:
        return FALLBACK_THRESHOLDS
    medium, high = np.percentile(series, [MEDIUM_PERCENTILE, HIGH_PERCENTILE])
    return round(float(medium), 1), round(float(high), 1)


def risk_category(score: float) -> str:
    """LOW below the historical median, HIGH at/above the 85th percentile."""
    medium, high = risk_thresholds()
    if score < medium:
        return "LOW"
    if score < high:
        return "MEDIUM"
    return "HIGH"


def _finite_mean(values: pd.Series) -> float | None:
    """Return a finite mean, rather than allowing missing source values to leak as NaN."""
    numeric = pd.to_numeric(values, errors="coerce").replace([float("inf"), float("-inf")], np.nan).dropna()
    if numeric.empty:
        return None
    value = float(numeric.mean())
    return value if math.isfinite(value) else None


def _clamp(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return max(0.0, min(100.0, value))


def calculate_current_risk(events: pd.DataFrame, articles: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Return the current-risk score and event-level calculation details.

    ``event_score`` / ``sentiment_score`` are ``None`` when that source has no
    valid observations; the composite then uses only the available source
    (its weight renormalised to 100%). ``composite_score`` is ``None`` only
    when neither source has usable data, and callers must exclude it.
    """
    event_data = events.copy()
    for column in ("GoldsteinScale", "AvgTone", "NumMentions"):
        if column not in event_data:
            event_data[column] = pd.Series(dtype=float)
    event_data["goldstein_risk_component"] = normalise_goldstein(event_data["GoldsteinScale"])
    event_data["tone_risk"] = normalise_tone(event_data["AvgTone"])
    event_data["event_risk"] = (
        GOLDSTEIN_WEIGHT * event_data["goldstein_risk_component"]
        + TONE_WEIGHT * event_data["tone_risk"]
    )

    valid_events = event_data.dropna(subset=["event_risk"])
    mentions = (
        pd.to_numeric(valid_events["NumMentions"], errors="coerce")
        .replace([float("inf"), float("-inf")], np.nan)
        .fillna(0)
        .clip(lower=0)
    )
    if not valid_events.empty and mentions.sum() > 0:
        event_score = float((valid_events["event_risk"] * mentions).sum() / mentions.sum() * 100)
    else:
        mean = _finite_mean(valid_events["event_risk"])
        event_score = None if mean is None else mean * 100

    article_scores = (
        pd.to_numeric(articles["sentiment_score"], errors="coerce")
        if "sentiment_score" in articles
        else pd.Series(dtype=float)
    )
    sentiment_mean = _finite_mean((1 - article_scores) / 2)
    sentiment_score = None if sentiment_mean is None else sentiment_mean * 100

    event_score = _clamp(event_score)
    sentiment_score = _clamp(sentiment_score)

    weighted = [(EVENT_WEIGHT, event_score), (SENTIMENT_WEIGHT, sentiment_score)]
    available = [(weight, value) for weight, value in weighted if value is not None]
    if available:
        total_weight = sum(weight for weight, _ in available)
        composite = _clamp(sum(weight * value for weight, value in available) / total_weight)
    else:
        composite = None

    return {
        "event_score": event_score,
        "sentiment_score": sentiment_score,
        "composite_score": composite,
        "category": None if composite is None else risk_category(composite),
    }, event_data
