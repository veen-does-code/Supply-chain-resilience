"""Illustrative maritime chokepoint lookup and route heuristic.

This is deliberately not vessel tracking or geospatial pathfinding.  It makes
the route assumption visible and repeatable for a hackathon demonstration.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chokepoint:
    key: str
    name: str
    latitude: float
    longitude: float
    country_codes: tuple[str, ...]      # ISO-3 actor codes (fallback when an event has no location)
    search_terms: tuple[str, ...]       # GDELT DOC API query terms
    fips_codes: tuple[str, ...] = ()    # GDELT ActionGeo_CountryCode (FIPS 10-4) for country-level events
    radius_km: float = 250.0            # precise event locations must fall within this radius
    title_terms: tuple[str, ...] = ()   # a headline must mention one of these to count as relevant


# Radii are chosen to cover the waterway and its ports while excluding nearby
# capitals whose unrelated news would otherwise dominate (e.g. Cairo is ~115 km
# from the Suez Canal midpoint, so Suez uses 100 km).
CHOKEPOINTS = {
    "hormuz": Chokepoint(
        "hormuz", "Strait of Hormuz", 26.57, 56.25, ("IRN", "OMN", "ARE"),
        ("Iran", "Oman", "United Arab Emirates", "Strait of Hormuz"),
        fips_codes=("IR", "MU", "AE"), radius_km=300,
        title_terms=("Hormuz", "Iran", "Oman", "UAE", "Emirates", "Persian Gulf", "Gulf of Oman", "Bandar Abbas", "Fujairah"),
    ),
    "bab_el_mandeb": Chokepoint(
        "bab_el_mandeb", "Bab-el-Mandeb", 12.58, 43.33, ("YEM", "DJI", "ERI"),
        ("Yemen", "Djibouti", "Eritrea", "Bab-el-Mandeb", "Red Sea"),
        fips_codes=("YM", "DJ", "ER"), radius_km=300,
        title_terms=("Bab-el-Mandeb", "Bab el-Mandeb", "Red Sea", "Yemen", "Houthi", "Djibouti", "Eritrea", "Aden", "Hodeidah"),
    ),
    "suez": Chokepoint(
        "suez", "Suez Canal", 30.44, 32.35, ("EGY",), ("Egypt", "Suez Canal"),
        fips_codes=("EG",), radius_km=100,
        title_terms=("Suez", "Egypt", "Port Said", "Ismailia", "SUMED"),
    ),
    "malacca": Chokepoint(
        "malacca", "Strait of Malacca", 2.50, 101.00, ("IDN", "MYS", "SGP"),
        ("Indonesia", "Malaysia", "Singapore", "Strait of Malacca"),
        fips_codes=("ID", "MY", "SN"), radius_km=400,
        title_terms=("Malacca", "Singapore", "Malaysia", "Indonesia", "Sumatra"),
    ),
    "bosphorus": Chokepoint(
        "bosphorus", "Turkish Straits / Bosphorus", 41.12, 29.07, ("TUR",),
        ("Turkey", "Turkish Straits", "Bosphorus"),
        fips_codes=("TU",), radius_km=80,
        title_terms=("Bosphorus", "Bosporus", "Turkish Straits", "Dardanelles", "Istanbul", "Turkey", "Türkiye"),
    ),
    "gibraltar": Chokepoint(
        "gibraltar", "Strait of Gibraltar", 35.98, -5.61, ("ESP", "MAR"),
        ("Spain", "Morocco", "Strait of Gibraltar"),
        fips_codes=("SP", "MO", "GI"), radius_km=100,
        title_terms=("Gibraltar", "Tangier", "Algeciras", "Ceuta"),
    ),
    "panama": Chokepoint(
        "panama", "Panama Canal", 9.08, -79.68, ("PAN",), ("Panama", "Panama Canal"),
        fips_codes=("PM",), radius_km=80,
        title_terms=("Panama",),
    ),
    "cape_good_hope": Chokepoint(
        "cape_good_hope", "Cape of Good Hope", -34.36, 18.47, ("ZAF",),
        ("South Africa", "Cape of Good Hope"),
        fips_codes=("SF",), radius_km=150,
        title_terms=("Cape of Good Hope", "Cape Town", "South Africa", "around Africa", "Cape route"),
    ),
}

REGIONS = (
    "Persian Gulf",
    "Middle East",
    "South Asia",
    "Southeast Asia",
    "East Asia",
    "Europe",
    "Mediterranean",
    "North America East Coast",
    "North America West Coast",
    "West Africa",
)

DEFAULT_VARIANT = "Standard route"
SUEZ = "Via Suez Canal (Red Sea)"
CAPE = "Via Cape of Good Hope"
PANAMA = "Via Panama Canal"

# Sourced transit-time context shown next to a routing variant.
VARIANT_TRANSIT_NOTES = {
    CAPE: "~10–16 days longer than via Suez (EIA, S&P Global, Lloyd's List)",
}

# Each pair maps routing-variant labels to an ordered tuple of CHOKEPOINTS
# keys; the first variant is the default. An EMPTY tuple is a deliberate,
# documented open-ocean corridor, which is NOT the same as an "unknown pair"
# (a pair absent from this table). Cape of Good Hope variants (issue #12)
# model the diversion shippers used during the Red Sea crisis.
_ROUTES: dict[tuple[str, str], dict[str, tuple[str, ...]]] = {
    ("Persian Gulf", "East Asia"): {DEFAULT_VARIANT: ("hormuz", "malacca")},
    ("Persian Gulf", "Southeast Asia"): {DEFAULT_VARIANT: ("hormuz", "malacca")},
    ("Persian Gulf", "South Asia"): {DEFAULT_VARIANT: ("hormuz",)},
    ("Persian Gulf", "Europe"): {SUEZ: ("hormuz", "bab_el_mandeb", "suez"), CAPE: ("hormuz", "cape_good_hope")},
    ("Persian Gulf", "Mediterranean"): {SUEZ: ("hormuz", "bab_el_mandeb", "suez"), CAPE: ("hormuz", "cape_good_hope", "gibraltar")},
    ("Persian Gulf", "North America East Coast"): {
        SUEZ: ("hormuz", "bab_el_mandeb", "suez", "gibraltar"), CAPE: ("hormuz", "cape_good_hope"),
    },
    ("Middle East", "East Asia"): {DEFAULT_VARIANT: ("hormuz", "malacca")},
    ("Middle East", "Southeast Asia"): {DEFAULT_VARIANT: ("hormuz", "malacca")},
    ("Middle East", "Europe"): {SUEZ: ("hormuz", "bab_el_mandeb", "suez"), CAPE: ("hormuz", "cape_good_hope")},
    ("Europe", "East Asia"): {SUEZ: ("suez", "bab_el_mandeb", "malacca"), CAPE: ("cape_good_hope", "malacca")},
    ("Europe", "Southeast Asia"): {SUEZ: ("suez", "bab_el_mandeb", "malacca"), CAPE: ("cape_good_hope", "malacca")},
    ("Europe", "North America East Coast"): {DEFAULT_VARIANT: ("gibraltar",)},
    ("Europe", "North America West Coast"): {DEFAULT_VARIANT: ("gibraltar", "panama")},
    ("East Asia", "North America West Coast"): {DEFAULT_VARIANT: ()},
    ("East Asia", "North America East Coast"): {
        PANAMA: ("panama",), SUEZ: ("malacca", "bab_el_mandeb", "suez", "gibraltar"), CAPE: ("malacca", "cape_good_hope"),
    },
    ("Southeast Asia", "Europe"): {SUEZ: ("malacca", "bab_el_mandeb", "suez"), CAPE: ("malacca", "cape_good_hope")},
    # West Africa (e.g. Nigerian crude) now has modeled corridors.
    ("West Africa", "Europe"): {DEFAULT_VARIANT: ()},
    ("West Africa", "Mediterranean"): {DEFAULT_VARIANT: ("gibraltar",)},
    ("West Africa", "North America East Coast"): {DEFAULT_VARIANT: ()},
    ("West Africa", "South Asia"): {DEFAULT_VARIANT: ("cape_good_hope",)},
    ("West Africa", "East Asia"): {DEFAULT_VARIANT: ("cape_good_hope", "malacca")},
    ("West Africa", "Southeast Asia"): {DEFAULT_VARIANT: ("cape_good_hope", "malacca")},
}


def route_variants(start: str, end: str) -> dict[str, list[Chokepoint]] | None:
    """Return every modeled routing variant for a pair (default first), or None if unsupported.

    A reversed pair uses the same variants with the chokepoint order reversed.
    """
    if start == end:
        return None
    if (start, end) in _ROUTES:
        return {label: [CHOKEPOINTS[key] for key in keys] for label, keys in _ROUTES[(start, end)].items()}
    if (end, start) in _ROUTES:
        return {label: [CHOKEPOINTS[key] for key in reversed(keys)] for label, keys in _ROUTES[(end, start)].items()}
    return None


def route_for(start: str, end: str, variant: str | None = None) -> list[Chokepoint] | None:
    """Return ordered chokepoints for a supported illustrative route.

    Returns ``None`` when the origin-destination pair has no rule at all —
    an unsupported pair; the caller should say so plainly and stop.

    Returns an empty list when the pair *is* covered but the modeled
    corridor legitimately has no major chokepoint (a documented open-ocean
    route, e.g. trans-Pacific). The caller must not treat this the same as
    "unsupported" — it is a correct answer, not a missing one.

    ``variant`` selects a routing variant; by default the first one is used.
    """
    variants = route_variants(start, end)
    if variants is None:
        return None
    if variant is None:
        return next(iter(variants.values()))
    return variants.get(variant)


def alternative_origins(end: str, exclude: str) -> list[str]:
    """Regions other than `exclude` with a known modeled route to `end`.

    Used by the Adaptive Procurement Orchestrator to find alternative
    sourcing origins worth comparing against the currently selected start
    region. Only pairs already present in the fixed rules table are
    considered -- this never invents a route for an unsupported pair, and a
    region whose only relationship to `end` is a documented open-ocean
    (chokepoint-free) corridor is included too, since that is still a valid,
    scoreable route in this model.
    """
    return [region for region in REGIONS if region not in (end, exclude) and route_for(region, end) is not None]
