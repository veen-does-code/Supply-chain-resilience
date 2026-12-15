"""Interactive, illustrative geospatial digital twin for modeled sea routes.

The app deliberately models only the listed regional hubs and chokepoints. It
is a decision-support simulation, not AIS vessel tracking or route planning.
"""

from __future__ import annotations

import math
from typing import Iterable

import pandas as pd
import pydeck as pdk

from risk_model import risk_thresholds
from routes import Chokepoint


# Representative offshore/port locations for the high-level regions used by
# routes.py. These anchors make the fixed route heuristic visible on a map.
REGION_COORDINATES: dict[str, tuple[float, float]] = {
    "Persian Gulf": (25.27, 55.30),
    "Middle East": (24.71, 46.68),
    "South Asia": (19.08, 72.88),
    "Southeast Asia": (1.29, 103.85),
    "East Asia": (31.23, 121.47),
    "Europe": (51.92, 4.48),
    "Mediterranean": (31.20, 29.92),
    "North America East Coast": (40.68, -74.04),
    "North America West Coast": (33.74, -118.27),
    "West Africa": (6.45, 3.39),
}


def _node_color(risk: float | None, affected: bool) -> list[int]:
    if affected:
        return [239, 68, 68]
    if risk is None or not math.isfinite(risk):
        return [148, 163, 184]
    medium, high = risk_thresholds()
    if risk >= high:
        return [239, 68, 68]
    if risk >= medium:
        return [245, 158, 11]
    return [34, 197, 94]


def create_twin_deck(
    start: str,
    end: str,
    route: Iterable[Chokepoint],
    node_risks: dict[str, float],
    affected_key: str | None = None,
    fallback_keys: set[str] | None = None,
) -> pdk.Deck:
    """Render route anchors, chokepoint nodes, and the modeled corridor."""
    route = list(route)
    fallback_keys = fallback_keys or set()
    start_lat, start_lon = REGION_COORDINATES[start]
    end_lat, end_lon = REGION_COORDINATES[end]
    def displayed_risk(checkpoint: Chokepoint) -> tuple[float, str]:
        value = node_risks.get(checkpoint.key)
        if value is not None and math.isfinite(value):
            if checkpoint.key in fallback_keys:
                return value, f"{value:.1f} / 100 (route-average fallback)"
            return value, f"{value:.1f} / 100"
        # This should only be reached if a caller bypasses app.py's fallback,
        # but it keeps the map safe and explicit rather than showing NaN.
        return 50.0, "50.0 / 100 (neutral fallback)"

    points = [
        {"name": start, "kind": "Origin", "latitude": start_lat, "longitude": start_lon,
         "risk": None, "color": [59, 130, 246]},
        *[
            {
                "name": checkpoint.name,
                "kind": "Chokepoint",
                "latitude": checkpoint.latitude,
                "longitude": checkpoint.longitude,
                "risk": displayed_risk(checkpoint)[1],
                "color": _node_color(displayed_risk(checkpoint)[0], checkpoint.key == affected_key),
            }
            for checkpoint in route
        ],
        {"name": end, "kind": "Destination", "latitude": end_lat, "longitude": end_lon,
         "risk": None, "color": [139, 92, 246]},
    ]
    path = [[point["longitude"], point["latitude"]] for point in points]
    midpoint = points[len(points) // 2]
    path_frame = pd.DataFrame([{"path": path}])
    point_frame = pd.DataFrame(points)
    return pdk.Deck(
        # Streamlit supplies this named basemap without requiring users to
        # configure a personal Mapbox token for the hackathon demo.
        map_style="dark",
        initial_view_state=pdk.ViewState(latitude=midpoint["latitude"], longitude=midpoint["longitude"], zoom=2.1, pitch=20),
        layers=[
            pdk.Layer("PathLayer", data=path_frame, get_path="path", get_color=[56, 189, 248], get_width=4, width_min_pixels=3),
            pdk.Layer(
                "ScatterplotLayer", data=point_frame, get_position="[longitude, latitude]",
                get_fill_color="color", get_radius=85000, radius_min_pixels=7,
                pickable=True,
            ),
        ],
        tooltip={"html": "<b>{name}</b><br/>{kind}<br/>Current risk: {risk}", "style": {"backgroundColor": "#0f172a", "color": "white"}},
    )


# Sourced closure impacts (issue #14). `closure_delay_days` is the extra
# one-way transit time when the chokepoint is fully closed and ships take the
# bypass; None means there is no sourced sea-route figure (Hormuz has no sea
# bypass at all, so a closure removes supply rather than delaying it).
DISRUPTION_PROFILES: dict[str, dict] = {
    "suez": {
        "bypass": "Reroute via Cape of Good Hope",
        "closure_delay_days": 14.0,
        "source": "EIA: Persian Gulf→ARA takes ~19 days via Suez vs nearly 35 via the Cape; "
                  "S&P Global: 10–14 days longer; UNCTAD: ~12 days Asia→Europe.",
    },
    "bab_el_mandeb": {
        "bypass": "Reroute via Cape of Good Hope",
        "closure_delay_days": 14.0,
        "source": "Same Cape diversion as Suez (EIA, S&P Global, Lloyd's List: 14–16 days Gulf→Rotterdam).",
    },
    "malacca": {
        "bypass": "Reroute via Sunda or Lombok–Makassar straits",
        "closure_delay_days": 2.5,
        "source": "Industry estimate reported by Emirates 24/7 (2010): diversion around Indonesia adds 2–3 days.",
    },
    "panama": {
        "bypass": "Reroute via Suez or Cape of Good Hope",
        "closure_delay_days": 17.0,
        "source": "EIA: US Gulf Coast→Japan adds ~17 days via Suez, ~21 via the Cape, vs Panama.",
    },
    "hormuz": {
        "bypass": "No sea bypass — pipelines only (Saudi East–West up to ~7 mb/d, UAE ADCOP ~1.8 mb/d, vs ~20 mb/d normally through Hormuz)",
        "closure_delay_days": None,
        "source": "Al Jazeera (Mar 2026) and Kpler (Jul 2026) on East–West and ADCOP capacity.",
    },
    "bosphorus": {"bypass": "No practical sea bypass", "closure_delay_days": None, "source": "No sourced delay figure."},
    "gibraltar": {"bypass": "No practical sea bypass", "closure_delay_days": None, "source": "No sourced delay figure."},
    "cape_good_hope": {"bypass": "No practical sea bypass", "closure_delay_days": None, "source": "No sourced delay figure."},
}


def run_scenario(base_score: float, node_risks: dict[str, float], affected_key: str | None, severity: int) -> dict:
    """Calculate transparent, bounded what-if outputs for a selected shock.

    Risk: the shock adds up to `severity` points, weighted by the selected
    chokepoint's current observed risk. Delay: severity × the sourced
    full-closure delay for that chokepoint, or None when no sourced figure
    exists (reported as "not modelled" rather than invented).
    """
    current_node_risk = node_risks.get(affected_key or "", 0.0)
    exposure = (current_node_risk / 100) if current_node_risk is not None else 0.5
    shock_points = severity * (0.35 + 0.65 * exposure)
    projected_risk = min(100.0, base_score + shock_points)
    profile = DISRUPTION_PROFILES.get(affected_key or "")
    if profile is None or severity <= 0:
        delay = 0.0
    elif profile["closure_delay_days"] is None:
        delay = None
    else:
        delay = round((severity / 100) * profile["closure_delay_days"], 1)
    return {
        "projected_risk": projected_risk,
        "risk_change": projected_risk - base_score,
        "estimated_delay_days": delay,
        "bypass": profile["bypass"] if profile else None,
        "source": profile["source"] if profile else None,
    }
