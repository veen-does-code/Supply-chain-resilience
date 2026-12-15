"""Experimental next-snapshot risk forecast, gated by a walk-forward backtest.

Issues #5 and #15: the earlier version trained Linear/Logistic Regression on
a historical series built with a *different* formula from the live score, and
deployed it even though both models lost to simple baselines.

This version:
* only uses univariate methods that learn from the series being forecast,
  so there is never a train/serve formula mismatch;
* backtests every candidate walk-forward on the bundled historical daily
  event-risk series (built with the same ``risk_model.event_risk`` used live);
* deploys the method with the lowest backtest MAE. Persistence ("next =
  current") is always a candidate, so a model is only used if it beats it.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from risk_model import event_risk, risk_category


HISTORY_FILE = Path(__file__).with_name("historical_events.csv")
MINIMUM_LIVE_OBSERVATIONS = 3
EWMA_ALPHA = 0.5
AR_MINIMUM_POINTS = 8


def _persistence(series: np.ndarray) -> float:
    return float(series[-1])


def _ewma(series: np.ndarray) -> float:
    return float(pd.Series(series).ewm(alpha=EWMA_ALPHA, adjust=False).mean().iloc[-1])


def _ar1(series: np.ndarray) -> float | None:
    """One-lag linear autoregression fitted on the series itself."""
    if len(series) < AR_MINIMUM_POINTS:
        return None
    previous, following = series[:-1], series[1:]
    if np.allclose(previous, previous[0]):
        return None
    slope, intercept = np.polyfit(previous, following, 1)
    return float(intercept + slope * series[-1])


METHODS = {
    "Persistence (next = current)": _persistence,
    f"EWMA (alpha={EWMA_ALPHA})": _ewma,
    "AR(1) linear regression": _ar1,
}


def historical_series() -> pd.Series:
    """Daily event-risk (0..100) from the bundled history, same formula as live."""
    data = pd.read_csv(HISTORY_FILE).sort_values("date")
    return (100 * event_risk(data["avg_goldstein"], data["avg_tone"])).dropna().reset_index(drop=True)


def backtest(series: pd.Series, warmup: int = 10) -> dict[str, float]:
    """Walk-forward one-step MAE for every method, trained only on the past."""
    values = series.to_numpy(dtype=float)
    errors: dict[str, list[float]] = {name: [] for name in METHODS}
    for cut in range(warmup, len(values)):
        past, actual = values[:cut], values[cut]
        for name, method in METHODS.items():
            prediction = method(past)
            if prediction is None:
                prediction = _persistence(past)
            errors[name].append(abs(prediction - actual))
    return {name: float(np.mean(values_)) for name, values_ in errors.items() if values_}


@lru_cache(maxsize=1)
def selected_method() -> tuple[str, dict[str, float]]:
    """Pick the lowest-MAE method from the historical backtest (cached)."""
    try:
        scores = backtest(historical_series())
    except (OSError, KeyError, ValueError):
        return "Persistence (next = current)", {}
    if not scores:
        return "Persistence (next = current)", {}
    return min(scores, key=scores.get), scores


def forecast_next_snapshot(history: pd.DataFrame) -> dict | None:
    """Forecast the next route observation, or return None until history is sufficient."""
    if len(history) < MINIMUM_LIVE_OBSERVATIONS:
        return None
    scores = pd.to_numeric(history["risk_score"], errors="coerce").dropna().to_numpy(dtype=float)
    if len(scores) < MINIMUM_LIVE_OBSERVATIONS:
        return None

    method_name, backtest_mae = selected_method()
    prediction = METHODS[method_name](scores)
    if prediction is None:  # e.g. AR(1) selected but too few live points yet
        method_name = "Persistence (next = current)"
        prediction = _persistence(scores)
    prediction = max(0.0, min(100.0, prediction))

    return {
        "predicted_score": prediction,
        "predicted_category": risk_category(prediction),
        "change_from_current": prediction - float(scores[-1]),
        "method": method_name,
        "backtest_mae": backtest_mae,
        "live_observations": len(scores),
    }
