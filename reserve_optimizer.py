"""Strategic reserve drawdown as a small linear program (issue #13).

Decision variables, for each day t of the horizon (all in days of normal
import demand):

    d_t   reserve drawdown
    s_t   shallow shortfall, up to DEMAND_RESTRAINT_TOLERANCE of daily demand
          (absorbable by demand restraint / fuel switching)
    x_t   deep shortfall beyond that tolerance
    z     the worst single-day deep shortfall (max_t x_t)

Minimise   sum_t (SHALLOW_COST * s_t + DEEP_COST * x_t + EARLY_PREFERENCE * t * d_t) + PEAK_COST * horizon * z

subject to d_t + s_t + x_t = gap_t                (every gap is covered or counted)
           s_t <= DEMAND_RESTRAINT_TOLERANCE
           d_t <= max_release_fraction             (daily release-rate limit)
           sum_t d_t <= reserve_days - safety_floor (the floor is never breached)
           x_t <= z
           all variables >= 0

Deep shortfalls cost more than shallow ones, and the z term penalises the
worst day, so a limited reserve is spread to cap the worst days instead of
being spent greedily on the first days. The tiny EARLY_PREFERENCE term breaks ties toward earlier days, whose
gap estimates are the least uncertain.

The supply-gap profile is an illustrative stress profile derived from the
Digital Twin risk, not a demand or supply forecast.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from risk_model import risk_thresholds


MAX_GAP_FRACTION = 0.45
DEMAND_RESTRAINT_TOLERANCE = 0.10
SHALLOW_COST = 1.0
DEEP_COST = 5.0
PEAK_COST = 2.0
EARLY_PREFERENCE = 1e-4
DEFAULT_MAX_RELEASE = 0.30


def supply_gap_profile(projected_risk: float, horizon_days: int) -> np.ndarray:
    """Daily gap as a fraction of demand: 0 at the MEDIUM threshold, up to 45% at risk 100, escalating over the horizon."""
    medium, _ = risk_thresholds()
    maximum_gap = min(MAX_GAP_FRACTION, max(0.0, MAX_GAP_FRACTION * (projected_risk - medium) / max(1.0, 100.0 - medium)))
    days = np.arange(horizon_days)
    escalation = 0.65 + 0.35 * days / max(1, horizon_days - 1)
    return maximum_gap * escalation


def optimise_reserve_drawdown(
    projected_risk: float,
    reserve_days: int,
    safety_floor_days: int,
    horizon_days: int,
    max_release_fraction: float = DEFAULT_MAX_RELEASE,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Solve the drawdown LP and return the daily schedule and summary metrics."""
    gap = supply_gap_profile(projected_risk, horizon_days)
    usable = max(0.0, float(reserve_days - safety_floor_days))
    n = horizon_days

    # Variable order: [d_0..d_n-1, s_0..s_n-1, x_0..x_n-1, z]
    cost = np.concatenate([
        EARLY_PREFERENCE * np.arange(1, n + 1), np.full(n, SHALLOW_COST), np.full(n, DEEP_COST), [PEAK_COST * n],
    ])
    zeros = np.zeros((n, n))
    equality = np.hstack([np.eye(n), np.eye(n), np.eye(n), np.zeros((n, 1))])
    budget = np.concatenate([np.ones(n), np.zeros(2 * n), [0.0]]).reshape(1, -1)
    peak = np.hstack([zeros, zeros, np.eye(n), -np.ones((n, 1))])  # x_t - z <= 0
    bounds = [(0, max_release_fraction)] * n + [(0, DEMAND_RESTRAINT_TOLERANCE)] * n + [(0, None)] * n + [(0, None)]

    solution = linprog(
        cost, A_ub=np.vstack([budget, peak]), b_ub=np.concatenate([[usable], np.zeros(n)]),
        A_eq=equality, b_eq=gap, bounds=bounds, method="highs",
    )
    if solution.status != 0:  # cannot happen for this always-feasible LP, but never show a broken plan
        drawdown = np.zeros(n)
    else:
        drawdown = np.clip(solution.x[:n], 0, None)
    uncovered = np.clip(gap - drawdown, 0, None)
    remaining = safety_floor_days + usable - np.cumsum(drawdown)

    schedule = pd.DataFrame({
        "Day": np.arange(1, n + 1),
        "Forecast supply gap (% of daily demand)": gap * 100,
        "Recommended reserve drawdown (days)": drawdown,
        "Uncovered gap (% of daily demand)": uncovered * 100,
        "Reserve remaining (days)": remaining,
    })
    return schedule, {
        "total_drawdown": float(drawdown.sum()),
        "reserve_remaining": float(remaining[-1]) if n else float(reserve_days),
        "uncovered_gap": float(uncovered.sum()),
        "peak_gap_percent": float(gap.max() * 100) if n else 0.0,
        "worst_day_uncovered_percent": float(uncovered.max() * 100) if n else 0.0,
        "optimal": bool(solution.status == 0),
    }
