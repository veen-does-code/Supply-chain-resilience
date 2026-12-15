"""Evidence that the score tracks reality (issues #26, #27, #28).

All three analyses run on the bundled per-chokepoint daily history
(``data/chokepoint_daily.csv``), scored with the same formula as the live
app, so the results describe the model the dashboard actually uses.

* ``event_study``: do Hormuz scores rise around sourced vessel attacks?
* ``market_comparison``: do Hormuz scores move with Brent crude?
* ``weight_sensitivity``: how much do categories and rankings move if any
  weight changes by ±20%?

The bundled window (1–20 Aug 2026) is short, so every result carries a
permutation p-value or sample size and should be read as indicative.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from risk_model import DEFAULT_WEIGHTS, Weights, daily_history_scores, risk_thresholds

DATA = Path(__file__).with_name("data")
INCIDENTS_FILE = DATA / "incidents.csv"
BRENT_FILE = DATA / "brent_daily.csv"
PERMUTATIONS = 10_000
SENSITIVITY_FACTORS = (0.8, 1.2)
SENSITIVITY_WEIGHTS = ("goldstein", "tone", "conflict", "event", "anomaly")


def _permutation_p(values: np.ndarray, mask: np.ndarray, seed: int = 0) -> float:
    """One-sided p-value that mean(values[mask]) - mean(values[~mask]) is this large by chance."""
    observed = values[mask].mean() - values[~mask].mean()
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(PERMUTATIONS):
        shuffled = rng.permutation(mask)
        if values[shuffled].mean() - values[~shuffled].mean() >= observed:
            count += 1
    return (count + 1) / (PERMUTATIONS + 1)


def incidents() -> pd.DataFrame:
    try:
        return pd.read_csv(INCIDENTS_FILE, dtype=str)
    except OSError:
        return pd.DataFrame(columns=["date", "chokepoint", "incident", "source"])


@lru_cache(maxsize=1)
def event_study(chokepoint: str = "hormuz", lag_days: int = 1) -> dict:
    """Compare the chokepoint's score on incident days (+ lag for reporting) with other days."""
    scores = daily_history_scores()
    if scores.empty:
        return {}
    series = scores[scores["chokepoint"] == chokepoint].set_index("date").sort_index()
    others = scores[scores["chokepoint"] != chokepoint].groupby("date")["score"].median()
    dates = pd.to_datetime(series.index)
    incident_dates = pd.to_datetime(incidents().query("chokepoint == @chokepoint")["date"])
    window = set()
    for day in incident_dates:
        window.update(day + pd.Timedelta(days=offset) for offset in range(lag_days + 1))
    mask = np.array([day in window for day in dates])
    result = {"chokepoint": chokepoint, "days": int(len(series)), "window_days": int(mask.sum()),
              "series": series.assign(others_median=others.reindex(series.index), in_window=mask)}
    for column in ("score", "event_score", "anomaly_score", "conflict_share"):
        values = series[column].to_numpy(dtype=float)
        result[column] = {
            "window_mean": float(values[mask].mean()),
            "other_mean": float(values[~mask].mean()),
            "difference": float(values[mask].mean() - values[~mask].mean()),
            "p_value": _permutation_p(values, mask) if 0 < mask.sum() < len(mask) else None,
        }
    ranks = scores.pivot(index="date", columns="chokepoint", values="score").rank(axis=1, ascending=False)[chokepoint]
    result["mean_rank"] = float(ranks.mean())
    result["above_others_median_share"] = float((series["score"] > others.reindex(series.index)).mean())
    return result


@lru_cache(maxsize=1)
def market_comparison(chokepoint: str = "hormuz") -> dict:
    """Correlate daily scores with Brent's next-day absolute log return (trading days only)."""
    scores = daily_history_scores()
    try:
        brent = pd.read_csv(BRENT_FILE, dtype={"date": str})
    except OSError:
        return {}
    if scores.empty or brent.empty:
        return {}
    brent = brent.sort_values("date").reset_index(drop=True)
    brent["abs_return"] = np.log(brent["brent_usd"]).diff().abs()
    brent["next_abs_return"] = brent["abs_return"].shift(-1)
    series = scores[scores["chokepoint"] == chokepoint].set_index("date")["score"]
    joined = brent.set_index("date").join(series.rename("score"), how="inner").dropna(subset=["score", "next_abs_return"])
    out = {"chokepoint": chokepoint, "n": int(len(joined)), "joined": joined}
    if len(joined) < 5:
        return out
    for column in ("abs_return", "next_abs_return"):
        x, y = joined["score"].to_numpy(dtype=float), joined[column].to_numpy(dtype=float)
        observed = float(np.corrcoef(x, y)[0, 1])
        rng = np.random.default_rng(0)
        null = np.array([np.corrcoef(rng.permutation(x), y)[0, 1] for _ in range(PERMUTATIONS)])
        out[column] = {"pearson_r": observed, "p_value": float(((np.abs(null) >= abs(observed)).sum() + 1) / (PERMUTATIONS + 1))}
    return out


def _spearman(a: pd.Series, b: pd.Series) -> float:
    return float(a.rank().corr(b.rank()))


@lru_cache(maxsize=1)
def weight_sensitivity() -> pd.DataFrame:
    """Re-score the history with each weight at ×0.8 and ×1.2 (thresholds recalibrated each time)."""
    base = daily_history_scores(DEFAULT_WEIGHTS)
    if base.empty:
        return pd.DataFrame()

    def categories(frame: pd.DataFrame, weights: Weights) -> pd.Series:
        medium, high = risk_thresholds(weights)
        return pd.cut(frame["score"], [-np.inf, medium, high, np.inf], right=False, labels=["LOW", "MEDIUM", "HIGH"])

    base_categories = categories(base, DEFAULT_WEIGHTS)
    rows = []
    for name in SENSITIVITY_WEIGHTS:
        for factor in SENSITIVITY_FACTORS:
            weights = DEFAULT_WEIGHTS.scaled(**{name: factor})
            scored = daily_history_scores(weights)
            agreement = float((categories(scored, weights) == base_categories).mean())
            rank_corr = np.nanmean([
                _spearman(base.loc[base["date"] == day, "score"].reset_index(drop=True),
                          scored.loc[scored["date"] == day, "score"].reset_index(drop=True))
                for day in base["date"].unique()
            ])
            medium, high = risk_thresholds(weights)
            rows.append({
                "weight": name, "factor": factor, "category_agreement": agreement,
                "mean_daily_rank_correlation": float(rank_corr),
                "max_score_change": float((scored["score"] - base["score"]).abs().max()),
                "medium_threshold": medium, "high_threshold": high,
            })
    return pd.DataFrame(rows)


def route_sensitivity(successful: list[dict]) -> pd.DataFrame:
    """Re-score the *current* route under each ±20% weight change, including sentiment.

    The history has no sentiment, so this is where the sentiment weight is
    tested: on the live (or replayed) evidence behind the current route.
    """
    from risk_model import calculate_current_risk, risk_category

    if not successful:
        return pd.DataFrame()
    rows = []
    variants = [("default", 1.0, DEFAULT_WEIGHTS)] + [
        (name, factor, DEFAULT_WEIGHTS.scaled(**{name: factor}))
        for name in (*SENSITIVITY_WEIGHTS, "sentiment") for factor in SENSITIVITY_FACTORS
    ]
    for name, factor, weights in variants:
        scores = []
        for item in successful:
            result, _ = calculate_current_risk(item["events"], item["articles"], anomaly=item["score"]["anomaly_score"], weights=weights)
            if result["composite_score"] is not None:
                scores.append(result["composite_score"])
        if scores:
            route_score = max(scores)
            rows.append({"weight": name, "factor": factor, "route_score": route_score, "category": risk_category(route_score, weights)})
    return pd.DataFrame(rows)
