"""Approximate sea transit times for every modeled origin × routing option (issue #29).

Distances follow a small hand-built sea-lane graph: ports, the eight
chokepoints and offshore waypoints (e.g. off Oman, the Gulf of Aden, Ushant,
Agulhas). Each route leg is the shortest path through *waypoints only*, so a
leg can never slip through a chokepoint the route doesn't use; a Cape route
can't sneak through Suez, for example. Great-circle legs between offshore
waypoints keep the path at sea.

Speed is calibrated to the EIA's sourced voyage time: Persian Gulf →
Amsterdam-Rotterdam-Antwerp takes ~19 days via Suez and nearly 35 via the
Cape. ``tests`` check both. Results are planning estimates, not schedules:
no port calls, canal queues or weather.
"""

from __future__ import annotations

import heapq
import math
from functools import lru_cache

from routes import CHOKEPOINTS, route_variants

TANKER_SPEED_KNOTS = 14.0  # reproduces EIA's ~19 days (Suez) and ~35 days (Cape) Gulf -> ARA
CANAL_TRANSIT_DAYS = {"suez": 0.5, "panama": 1.0}

# Ports representing each region (crude loading or discharge areas).
PORTS = {
    "Persian Gulf": (26.64, 50.16),        # Ras Tanura
    "Middle East": (26.64, 50.16),         # routes via Hormuz, so the Gulf terminal
    "South Asia": (18.90, 72.80),          # Mumbai
    "Southeast Asia": (1.26, 103.80),      # Singapore
    "East Asia": (30.60, 122.20),          # Ningbo-Zhoushan / Shanghai
    "Europe": (51.95, 4.05),               # Rotterdam
    "Mediterranean": (37.20, 15.20),       # Augusta, Sicily
    "North America East Coast": (40.45, -73.80),   # New York
    "North America West Coast": (33.70, -118.30),  # Los Angeles / Long Beach
    "West Africa": (4.40, 7.10),           # Bonny, Nigeria
}

WAYPOINTS = {
    "oman": (22.6, 60.0), "aden": (12.6, 47.0), "red_sea": (20.0, 38.6), "port_said": (31.5, 32.4),
    "crete": (34.0, 24.0), "sicily_channel": (37.3, 11.5), "alboran": (37.6, 1.0),
    "st_vincent": (36.8, -9.5), "finisterre": (43.3, -9.8), "ushant": (48.6, -5.6), "dover": (51.0, 1.5),
    "sri_lanka": (5.5, 80.5), "sumatra_north": (6.0, 95.0), "singapore_strait": (1.2, 104.2),
    "south_china_sea": (10.0, 110.5), "taiwan_strait": (22.0, 117.0), "canaries": (28.0, -16.5),
    "cape_verde": (15.0, -19.5), "liberia_offshore": (4.0, -10.0), "gulf_of_guinea": (2.0, 0.0),
    "namibia_offshore": (-20.0, 8.0), "seychelles": (-4.0, 56.0), "south_madagascar": (-27.5, 46.5),
    "agulhas": (-36.0, 22.0), "south_indian": (-30.0, 55.0), "east_indian": (-8.0, 88.0),
    "south_atlantic": (-15.0, -5.0), "mid_atlantic": (10.0, -35.0), "windward": (20.0, -73.8),
    "caribbean_west": (12.5, -76.0), "antilles": (17.0, -61.5), "atlantic_central": (30.0, -35.0),
    # Gibraltar is not on every Mediterranean-to-Atlantic route in routes.py
    # (e.g. Gulf -> Europe via Suez), but ships physically pass it, so it
    # also exists as a plain waypoint. Other chokepoints have no such twin.
    "gibraltar_passage": (35.95, -5.6),
    "panama_pacific": (7.5, -80.5), "mexico_pacific": (15.5, -97.5), "north_pacific": (35.0, -150.0),
}

_EDGES = [
    ("Persian Gulf", "hormuz"), ("Middle East", "hormuz"), ("hormuz", "oman"), ("oman", "South Asia"),
    ("oman", "aden"), ("aden", "bab_el_mandeb"), ("bab_el_mandeb", "red_sea"), ("red_sea", "suez"),
    ("suez", "port_said"), ("port_said", "crete"), ("crete", "Mediterranean"), ("crete", "sicily_channel"),
    ("sicily_channel", "Mediterranean"), ("sicily_channel", "alboran"), ("alboran", "gibraltar"), ("alboran", "gibraltar_passage"),
    ("gibraltar_passage", "st_vincent"),
    ("gibraltar", "st_vincent"), ("st_vincent", "finisterre"), ("finisterre", "ushant"), ("ushant", "dover"),
    ("dover", "Europe"), ("gibraltar", "North America East Coast"),
    ("oman", "sri_lanka"), ("aden", "sri_lanka"), ("sri_lanka", "sumatra_north"), ("sumatra_north", "malacca"),
    ("malacca", "singapore_strait"), ("singapore_strait", "Southeast Asia"), ("singapore_strait", "south_china_sea"),
    ("south_china_sea", "taiwan_strait"), ("taiwan_strait", "East Asia"),
    ("oman", "seychelles"), ("seychelles", "south_madagascar"), ("south_madagascar", "agulhas"),
    ("agulhas", "cape_good_hope"), ("seychelles", "South Asia"),
    ("cape_good_hope", "namibia_offshore"), ("namibia_offshore", "cape_verde"), ("cape_verde", "canaries"),
    ("canaries", "st_vincent"), ("West Africa", "gulf_of_guinea"), ("gulf_of_guinea", "liberia_offshore"),
    ("liberia_offshore", "cape_verde"), ("gulf_of_guinea", "namibia_offshore"), ("liberia_offshore", "mid_atlantic"),
    ("cape_good_hope", "south_atlantic"), ("south_atlantic", "mid_atlantic"), ("mid_atlantic", "North America East Coast"),
    ("cape_good_hope", "south_indian"), ("south_indian", "east_indian"), ("east_indian", "sumatra_north"),
    ("panama", "caribbean_west"), ("caribbean_west", "windward"), ("windward", "North America East Coast"),
    ("caribbean_west", "antilles"), ("antilles", "atlantic_central"), ("atlantic_central", "gibraltar"),
    ("panama", "panama_pacific"), ("panama_pacific", "mexico_pacific"), ("mexico_pacific", "North America West Coast"),
    ("panama_pacific", "north_pacific"), ("north_pacific", "East Asia"), ("North America West Coast", "East Asia"),
]


def _coordinates(node: str) -> tuple[float, float]:
    if node in CHOKEPOINTS:
        return CHOKEPOINTS[node].latitude, CHOKEPOINTS[node].longitude
    return PORTS.get(node) or WAYPOINTS[node]


def great_circle_nm(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 3440.065 * 2 * math.asin(math.sqrt(h))


_GRAPH: dict[str, list[tuple[str, float]]] = {}
for _a, _b in _EDGES:
    _distance = great_circle_nm(_coordinates(_a), _coordinates(_b))
    _GRAPH.setdefault(_a, []).append((_b, _distance))
    _GRAPH.setdefault(_b, []).append((_a, _distance))


def _leg_nm(source: str, target: str) -> float:
    """Shortest distance from source to target passing only through offshore waypoints."""
    best = {source: 0.0}
    queue = [(0.0, source)]
    while queue:
        distance, node = heapq.heappop(queue)
        if node == target:
            return distance
        if distance > best.get(node, math.inf):
            continue
        for neighbour, length in _GRAPH.get(node, []):
            if neighbour != target and neighbour not in WAYPOINTS:
                continue
            candidate = distance + length
            if candidate < best.get(neighbour, math.inf):
                best[neighbour] = candidate
                heapq.heappush(queue, (candidate, neighbour))
    raise ValueError(f"No sea path from {source} to {target}")


@lru_cache(maxsize=None)
def route_distance_nm(start: str, end: str, variant: str) -> float | None:
    variants = route_variants(start, end)
    if not variants or variant not in variants:
        return None
    nodes = [start, *[chokepoint.key for chokepoint in variants[variant]], end]
    return sum(_leg_nm(a, b) for a, b in zip(nodes, nodes[1:]))


def transit_days(start: str, end: str, variant: str) -> float | None:
    """Approximate one-way sailing days (plus canal transits) at TANKER_SPEED_KNOTS."""
    distance = route_distance_nm(start, end, variant)
    if distance is None:
        return None
    canals = sum(CANAL_TRANSIT_DAYS.get(chokepoint.key, 0.0) for chokepoint in route_variants(start, end)[variant])
    return distance / (TANKER_SPEED_KNOTS * 24) + canals


def pareto_efficient(risk: list[float | None], days: list[float | None]) -> list[bool | None]:
    """True for options no other option beats on both risk and transit time.

    An option is dominated if another has risk <= and days <=, with at least
    one strictly lower. Options missing either value are None (not compared).
    """
    flags: list[bool | None] = []
    for index, (r, d) in enumerate(zip(risk, days)):
        if r is None or d is None or (isinstance(r, float) and math.isnan(r)):
            flags.append(None)
            continue
        dominated = any(
            other_r is not None and other_d is not None and not (isinstance(other_r, float) and math.isnan(other_r))
            and other_r <= r and other_d <= d and (other_r < r or other_d < d)
            for other_index, (other_r, other_d) in enumerate(zip(risk, days)) if other_index != index
        )
        flags.append(not dominated)
    return flags
