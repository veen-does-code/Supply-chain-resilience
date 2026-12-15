"""Reliable live GDELT access with persistent, visible fallbacks.

Full technical exceptions are logged for debugging; callers only receive short
human-readable messages suitable for the dashboard.

Data can arrive from four places: a fresh live fetch, a locally pickled/CSV
cache from a prior successful fetch, or a bundled legacy snapshot file left
over from an earlier version of this project (iran_events.csv /
gdelt_sentiment.csv). Only the live path is guaranteed to match the current
column schema exactly, so every other path is passed through
_normalise_event_frame / _normalise_article_frame before use. If a snapshot
is missing a column that can't be reasonably inferred, normalisation returns
None and the caller falls through to the next option -- a schema mismatch in
an old file degrades gracefully instead of crashing the dashboard with a raw
KeyError later in the UI.

Event scoping (issues #2 and #9): every event source goes through the same
filter_events(). An event with a precise location counts toward a chokepoint
when it lies within that chokepoint's radius. A country-level event counts
when its country is one of the chokepoint's countries. Events with no
location (older files) fall back to actor country codes.

The bundled iran_events.csv was *collected* with an Iran-centric query, so it
is a biased sample for every other chokepoint. It is filtered normally, then
used for Hormuz only (status scope "hormuz_only").

Live events cover a rolling window of 15-minute GDELT exports (issue #8),
24 hours by default. Each export is cached on disk after the first download,
so a refresh fetches only the new files.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from io import BytesIO
import json
import logging
from pathlib import Path
from typing import Any
import zipfile

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from routes import Chokepoint


LOGGER = logging.getLogger(__name__)
LAST_UPDATE_URL = "https://data.gdeltproject.org/gdeltv2/lastupdate.txt"
DOC_API_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
CONNECT_TIMEOUT_SECONDS = 5
READ_TIMEOUT_SECONDS = 8
CACHE_DIRECTORY = Path(__file__).with_name(".gdelt_cache")
EXPORT_CACHE_DIRECTORY = CACHE_DIRECTORY / "exports"
EVENT_WINDOW_HOURS = 24
EXPORT_INTERVAL_MINUTES = 15
DOWNLOAD_WORKERS = 8

EVENT_COLUMNS = [
    "GLOBALEVENTID", "SQLDATE", "Actor1Name", "Actor1CountryCode", "Actor2Name", "Actor2CountryCode",
    "EventCode", "EventBaseCode", "EventRootCode", "QuadClass", "GoldsteinScale", "NumMentions",
    "NumSources", "NumArticles", "AvgTone",
    "ActionGeo_Type", "ActionGeo_CountryCode", "ActionGeo_Lat", "ActionGeo_Long", "SOURCEURL",
]
# Zero-based positions in the GDELT 2.0 Event export (61 columns). Note that
# GDELT 1.0 daily files have only 58 columns with SOURCEURL at 57; in 2.0,
# 57 is ActionGeo_Long and SOURCEURL is 60.
EVENT_USECOLS = [0, 1, 6, 7, 16, 17, 26, 27, 28, 29, 30, 31, 32, 33, 34, 51, 53, 56, 57, 60]

# VADER is a general-purpose social-media lexicon: it scores "Hormuz shipping
# near standstill" as neutral. These domain terms (issue #10) make shipping
# disruption headlines register as negative. Values use VADER's -4..+4 scale.
DOMAIN_LEXICON = {
    "blockade": -2.5, "blockaded": -2.5, "standstill": -2.0, "closure": -1.5, "closed": -1.0,
    "disruption": -1.8, "disruptions": -1.8, "disrupted": -1.8, "halt": -1.5, "halted": -1.5,
    "halts": -1.5, "suspend": -1.2, "suspends": -1.2, "suspended": -1.2, "seized": -2.2,
    "seizure": -2.2, "seize": -2.2, "hijack": -3.0, "hijacked": -3.0, "piracy": -2.8,
    "pirates": -2.8, "missile": -2.0, "missiles": -2.0, "drone": -1.2, "drones": -1.2,
    "mine": -0.8, "mines": -1.2, "sanctions": -1.5, "sanction": -1.2, "reroute": -1.2,
    "rerouted": -1.2, "rerouting": -1.2, "diversion": -1.0, "diverted": -1.0, "slows": -0.8,
    "drops": -0.8, "shortage": -2.0, "shortages": -2.0, "tensions": -1.5, "escalation": -2.0,
    "defiant": -1.2, "fading": -1.0, "risk": -1.0, "risks": -1.0, "stalled": -1.2,
    "spill": -1.8, "spills": -1.8, "fouling": -1.5, "grounded": -1.0, "skyrocketing": -1.2,
    "resumes": 1.5, "resumed": 1.5, "reopens": 2.0, "reopened": 2.0, "ceasefire": 1.8,
}
_SENTIMENT_ANALYZER = SentimentIntensityAnalyzer()
_SENTIMENT_ANALYZER.lexicon.update(DOMAIN_LEXICON)
ARTICLE_COLUMNS = ["title", "url", "seendate", "domain", "language", "sourcecountry", "sentiment", "sentiment_score"]

# Columns a fallback file MUST have (directly or via an alias below) or the
# snapshot is treated as unusable rather than risking a crash downstream.
# Actor and location columns are optional: filter_events() uses whichever
# are present.
REQUIRED_EVENT_COLUMNS = ("GoldsteinScale", "AvgTone", "NumMentions")
REQUIRED_ARTICLE_COLUMNS = ("title", "sentiment_score")

# Best-effort aliases for older/differently-named columns in legacy files.
ARTICLE_COLUMN_ALIASES = {
    "sentiment_score": ("sentiment_score", "compound", "vader_compound", "vader_score", "polarity"),
    "seendate": ("seendate", "date", "published", "pub_date"),
    "sentiment": ("sentiment", "sentiment_label", "label"),
    "url": ("url", "link", "source_url", "sourceurl"),
    "domain": ("domain", "source", "source_domain"),
}


class LiveDataError(RuntimeError):
    """A concise dashboard-safe message after all fallback options fail."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _session() -> requests.Session:
    retry = Retry(
        total=2,
        connect=2,
        read=2,
        status=2,
        backoff_factor=0.4,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        raise_on_status=False,
    )
    session = requests.Session()
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    return session


def _request(session: requests.Session, url: str, **kwargs: Any) -> requests.Response:
    """Always use HTTPS and a short connect/read timeout pair."""
    secure_url = url.replace("http://", "https://", 1)
    return session.get(secure_url, timeout=(CONNECT_TIMEOUT_SECONDS, READ_TIMEOUT_SECONDS), **kwargs)


def _cache_path(name: str) -> Path:
    CACHE_DIRECTORY.mkdir(exist_ok=True)
    return CACHE_DIRECTORY / name


def _write_metadata(name: str, **values: str) -> None:
    _cache_path(name).write_text(json.dumps(values, indent=2), encoding="utf-8")


def _read_metadata(name: str) -> dict[str, str]:
    path = CACHE_DIRECTORY / name
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        LOGGER.exception("Could not read cached GDELT metadata")
        return {}


def _status(source: str, fetched_at: str, message: str, export_url: str = "", scope: str = "") -> dict[str, str]:
    return {"source": source, "fetched_at": fetched_at, "message": message, "export_url": export_url, "scope": scope}


def _normalise_event_frame(df: pd.DataFrame) -> pd.DataFrame | None:
    """Align any event dataframe (live, cached, or legacy) to EVENT_COLUMNS.

    Returns None if a required column can't be found, so the caller can fall
    through to the next data source instead of crashing later. Actor/country
    columns are filled with None if absent rather than required -- see the
    module docstring for why (the bundled legacy snapshot legitimately lacks
    them).
    """
    frame = df.copy()
    frame.columns = [str(column).strip() for column in frame.columns]
    missing_required = [column for column in REQUIRED_EVENT_COLUMNS if column not in frame.columns]
    if missing_required:
        LOGGER.warning("Event snapshot missing required columns %s; treating as unusable.", missing_required)
        return None
    for column in EVENT_COLUMNS:
        if column not in frame.columns:
            frame[column] = None
    frame["GoldsteinScale"] = pd.to_numeric(frame["GoldsteinScale"], errors="coerce")
    frame["AvgTone"] = pd.to_numeric(frame["AvgTone"], errors="coerce")
    frame["NumMentions"] = pd.to_numeric(frame["NumMentions"], errors="coerce")
    for column in ("ActionGeo_Type", "ActionGeo_Lat", "ActionGeo_Long"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame[EVENT_COLUMNS]


def _normalise_article_frame(df: pd.DataFrame) -> pd.DataFrame | None:
    """Align any article dataframe (live, cached, or legacy) to ARTICLE_COLUMNS.

    Applies best-effort column aliasing for legacy files, then returns None
    if a required column still can't be found -- same fall-through contract
    as _normalise_event_frame.
    """
    frame = df.copy()
    frame.columns = [str(column).strip() for column in frame.columns]
    for target, aliases in ARTICLE_COLUMN_ALIASES.items():
        if target in frame.columns:
            continue
        match = next((alias for alias in aliases if alias in frame.columns), None)
        if match:
            frame[target] = frame[match]
    missing_required = [column for column in REQUIRED_ARTICLE_COLUMNS if column not in frame.columns]
    if missing_required:
        LOGGER.warning("Article snapshot missing required columns %s; treating as unusable.", missing_required)
        return None
    frame["sentiment_score"] = pd.to_numeric(frame["sentiment_score"], errors="coerce")
    if "sentiment" not in frame.columns or frame["sentiment"].isna().all():
        frame["sentiment"] = pd.cut(
            frame["sentiment_score"],
            bins=[-float("inf"), -0.05, 0.05, float("inf")],
            labels=["Negative", "Neutral", "Positive"],
            include_lowest=True,
        ).astype(str)
    for column in ARTICLE_COLUMNS:
        if column not in frame.columns:
            frame[column] = None
    return frame[ARTICLE_COLUMNS]


def _latest_event_export_url(session: requests.Session) -> str:
    try:
        response = _request(session, LAST_UPDATE_URL)
        response.raise_for_status()
    except requests.RequestException as exc:
        LOGGER.exception("GDELT lastupdate.txt could not be fetched")
        raise LiveDataError("Live GDELT is not reachable on this network.") from exc
    urls = [line.split()[-1] for line in response.text.splitlines() if line.strip()]
    event_urls = [url.replace("http://", "https://", 1) for url in urls if url.lower().endswith(".export.csv.zip")]
    if not event_urls:
        raise LiveDataError("The latest GDELT update did not include an Event export.")
    return event_urls[0]


def window_export_urls(latest_url: str, hours: int = EVENT_WINDOW_HOURS) -> list[str]:
    """Return the export URLs covering `hours` ending at `latest_url` (newest first).

    GDELT names exports by their 15-minute timestamp, e.g.
    .../gdeltv2/20261215053000.export.CSV.zip, so earlier files can be
    derived without downloading the multi-megabyte master file list.
    """
    base, filename = latest_url.rsplit("/", 1)
    stamp = filename.split(".", 1)[0]
    latest = datetime.strptime(stamp, "%Y%m%d%H%M%S")
    count = max(1, int(hours * 60 / EXPORT_INTERVAL_MINUTES))
    return [
        f"{base}/{(latest - timedelta(minutes=EXPORT_INTERVAL_MINUTES * step)).strftime('%Y%m%d%H%M%S')}.export.CSV.zip"
        for step in range(count)
    ]


def _parse_export(content: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(BytesIO(content)) as archive:
        with archive.open(archive.namelist()[0]) as stream:
            return pd.read_csv(stream, sep="\t", header=None, names=EVENT_COLUMNS, usecols=EVENT_USECOLS, low_memory=False)


def _load_export(session: requests.Session, url: str) -> pd.DataFrame | None:
    """Download and parse one export, using the per-file disk cache when present."""
    cache_file = EXPORT_CACHE_DIRECTORY / (url.rsplit("/", 1)[-1] + ".pkl")
    if cache_file.exists():
        try:
            return pd.read_pickle(cache_file)
        except Exception:
            LOGGER.warning("Discarding unreadable cached export %s", cache_file.name)
    try:
        response = _request(session, url)
        if response.status_code == 404:  # GDELT occasionally skips an interval
            return None
        response.raise_for_status()
        frame = _parse_export(response.content)
    except (requests.RequestException, zipfile.BadZipFile, IndexError, pd.errors.ParserError):
        LOGGER.exception("Could not load GDELT export %s", url)
        return None
    try:
        EXPORT_CACHE_DIRECTORY.mkdir(parents=True, exist_ok=True)
        frame.to_pickle(cache_file)
    except OSError:
        LOGGER.warning("Could not cache export %s", cache_file.name)
    return frame


def _prune_export_cache(keep: set[str]) -> None:
    if not EXPORT_CACHE_DIRECTORY.exists():
        return
    for cached in EXPORT_CACHE_DIRECTORY.glob("*.pkl"):
        if cached.name not in keep:
            cached.unlink(missing_ok=True)


def _fetch_live_events(hours: int = EVENT_WINDOW_HOURS) -> tuple[pd.DataFrame, str, int]:
    """Load every export in the window; returns (events, latest_url, files_loaded)."""
    session = _session()
    # One lastupdate.txt request doubles as the connectivity check.
    latest_url = _latest_event_export_url(session)
    urls = window_export_urls(latest_url, hours)
    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        frames = list(pool.map(lambda url: _load_export(session, url), urls))
    _prune_export_cache({url.rsplit("/", 1)[-1] + ".pkl" for url in urls})
    if frames[0] is None:
        raise LiveDataError("The newest GDELT Event file could not be read.")
    loaded = [frame for frame in frames if frame is not None]
    events = pd.concat(loaded, ignore_index=True).drop_duplicates(subset="GLOBALEVENTID", keep="first")
    normalised = _normalise_event_frame(events)
    if normalised is None:
        raise LiveDataError("The newest GDELT Event file did not match the expected format.")
    return normalised, latest_url, len(loaded)


def _save_event_cache(events: pd.DataFrame, export_url: str) -> None:
    events.to_pickle(_cache_path("events.pkl"))
    _write_metadata("events.json", fetched_at=_now(), export_url=export_url)


def _load_event_cache() -> tuple[pd.DataFrame, dict[str, str]] | None:
    path = CACHE_DIRECTORY / "events.pkl"
    if not path.exists():
        return None
    try:
        events = pd.read_pickle(path)
    except Exception:
        LOGGER.exception("Could not load cached Event data")
        return None
    normalised = _normalise_event_frame(events)
    if normalised is None:
        return None
    return normalised, _read_metadata("events.json")


def _legacy_event_snapshot() -> tuple[pd.DataFrame, dict[str, str]] | None:
    """The bundled iran_events.csv, collected with an Iran-centric query.

    It is filtered like any other source by filter_events(), but because it
    is a biased sample for other chokepoints it is flagged with
    scope="hormuz_only" and used for Hormuz only.
    """
    path = Path(__file__).with_name("iran_events.csv")
    if not path.exists():
        return None
    try:
        raw = pd.read_csv(path)
    except Exception:
        LOGGER.exception("Could not read legacy event fallback")
        return None
    normalised = _normalise_event_frame(raw)
    if normalised is None:
        return None
    fetched_at = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
    return normalised, _status(
        "local", fetched_at,
        "Showing the bundled Hormuz/Iran snapshot; live data is unavailable.",
        scope="hormuz_only",
    )


def load_event_data(force_offline: bool = False) -> tuple[pd.DataFrame, dict[str, str]]:
    """Return live events when possible, otherwise a cached or bundled snapshot."""
    if not force_offline:
        try:
            events, export_url, files = _fetch_live_events()
            _save_event_cache(events, export_url)
            hours = files * EXPORT_INTERVAL_MINUTES / 60
            return events, _status("live", _now(), f"Live GDELT Event data loaded ({files} exports, ~{hours:g}h).", export_url)
        except (requests.RequestException, LiveDataError):
            LOGGER.exception("Live Event fetch failed; attempting fallback")
    cached = _load_event_cache()
    if cached:
        events, metadata = cached
        return events, _status(
            "cache", metadata.get("fetched_at", "an unknown time"),
            "Showing cached Event data; live refresh is unavailable.",
            metadata.get("export_url", ""),
        )
    local = _legacy_event_snapshot()
    if local:
        return local
    raise LiveDataError("Live data is unavailable and no compatible cached or local snapshot could be loaded.")


def _haversine_km(lat: pd.Series, lon: pd.Series, origin_lat: float, origin_lon: float) -> pd.Series:
    lat1, lon1 = np.radians(lat.astype(float)), np.radians(lon.astype(float))
    lat2, lon2 = np.radians(origin_lat), np.radians(origin_lon)
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def filter_events(events: pd.DataFrame, chokepoint: Chokepoint) -> pd.DataFrame:
    """Select events that happened at or near a chokepoint (issue #9).

    * Precise location (ActionGeo_Type 2-5: state, city, landmark): within
      ``chokepoint.radius_km`` of the chokepoint.
    * Country-level location (ActionGeo_Type 1): ActionGeo_CountryCode is one
      of the chokepoint's FIPS country codes.
    * No location at all (older files): actor country codes or actor names,
      as before.
    """
    if events.empty:
        return events.copy()
    frame = events
    for column in ("ActionGeo_Type", "ActionGeo_CountryCode", "ActionGeo_Lat", "ActionGeo_Long",
                   "Actor1CountryCode", "Actor2CountryCode", "Actor1Name", "Actor2Name"):
        if column not in frame:
            frame = frame.assign(**{column: None})
    geo_type = pd.to_numeric(frame["ActionGeo_Type"], errors="coerce")
    lat = pd.to_numeric(frame["ActionGeo_Lat"], errors="coerce")
    lon = pd.to_numeric(frame["ActionGeo_Long"], errors="coerce")

    has_point = lat.notna() & lon.notna()
    precise = has_point & (geo_type.isna() | (geo_type >= 2))
    distance = pd.Series(np.inf, index=frame.index)
    distance[has_point] = _haversine_km(lat[has_point], lon[has_point], chokepoint.latitude, chokepoint.longitude)
    near = precise & (distance <= chokepoint.radius_km)

    country_level = geo_type.eq(1)
    in_country = country_level & frame["ActionGeo_CountryCode"].fillna("").astype(str).str.upper().isin(chokepoint.fips_codes)

    no_location = ~has_point & ~country_level
    codes = set(chokepoint.country_codes)
    terms = "|".join(chokepoint.search_terms)
    actor_match = (
        frame["Actor1CountryCode"].fillna("").astype(str).str.upper().isin(codes)
        | frame["Actor2CountryCode"].fillna("").astype(str).str.upper().isin(codes)
        | frame["Actor1Name"].fillna("").astype(str).str.contains(terms, case=False, regex=True)
        | frame["Actor2Name"].fillna("").astype(str).str.contains(terms, case=False, regex=True)
    )
    return events[(near | in_country | (no_location & actor_match)).to_numpy()].copy()


def events_for_chokepoint(events: pd.DataFrame, chokepoint: Chokepoint, event_status: dict[str, str]) -> pd.DataFrame:
    """Filter events for a chokepoint, respecting a source's sampling scope.

    Every source goes through filter_events(). A source with scope
    "hormuz_only" (the bundled Iran-centric snapshot) is additionally treated
    as unavailable for every other chokepoint, because its collection query
    makes it unrepresentative there.
    """
    if event_status.get("scope") == "hormuz_only" and chokepoint.key != "hormuz":
        return events.iloc[0:0].copy()
    return filter_events(events, chokepoint)


def _article_query(chokepoint: Chokepoint) -> str:
    places = " OR ".join(f'"{term}"' if " " in term else term for term in chokepoint.search_terms)
    return f"({places}) (oil OR crude OR tanker OR shipping OR vessel OR strait OR port OR blockade OR navy OR sanctions) sourcelang:english"


def score_articles(articles: pd.DataFrame, chokepoint: Chokepoint) -> pd.DataFrame:
    """Keep headlines that name the chokepoint area and score them consistently.

    Issue #10: the DOC API matches on full text, so broad country terms pull
    in unrelated stories (e.g. domestic fuel-price notices). A headline must
    mention one of ``chokepoint.title_terms``; syndicated duplicates (same
    first eight words) are counted once. Sentiment is recomputed with the
    domain-augmented VADER lexicon for every source (live, cache and bundled
    files), so scores are comparable.
    """
    if articles.empty or "title" not in articles:
        return articles.iloc[0:0].copy() if not articles.empty else articles
    titles = articles["title"].fillna("").astype(str)
    if chokepoint.title_terms:
        pattern = "|".join(term.replace(" ", r"\s+") for term in chokepoint.title_terms)
        articles = articles[titles.str.contains(pattern, case=False, regex=True)].copy()
        titles = articles["title"].fillna("").astype(str)
    else:
        articles = articles.copy()
    # Syndicated copies of one story ("... - Breaking News", "... | Markets")
    # would otherwise be counted several times.
    story_key = titles.str.lower().str.replace(r"[^a-z0-9 ]", " ", regex=True).str.split().str[:8].str.join(" ")
    articles = articles[~story_key.duplicated()].copy()
    titles = articles["title"].fillna("").astype(str)
    articles["sentiment_score"] = titles.map(lambda title: _SENTIMENT_ANALYZER.polarity_scores(title)["compound"])
    articles["sentiment"] = pd.cut(
        articles["sentiment_score"], bins=[-float("inf"), -0.05, 0.05, float("inf")],
        labels=["Negative", "Neutral", "Positive"], include_lowest=True,
    ).astype(str)
    return articles


ARTICLE_TIMESPAN_LADDER = ("24h", "3d", "7d", "1m")


def _fetch_articles_for_timespan(session: requests.Session, chokepoint: Chokepoint, timespan: str) -> pd.DataFrame:
    response = _request(session, DOC_API_URL, params={"query": _article_query(chokepoint), "mode": "artlist", "format": "json", "maxrecords": 75, "timespan": timespan, "sort": "datedesc"})
    response.raise_for_status()
    try:
        return pd.DataFrame(response.json().get("articles", []))
    except ValueError as exc:
        LOGGER.exception("GDELT DOC returned non-JSON")
        raise LiveDataError("GDELT article data could not be read.") from exc


def _fetch_live_articles(chokepoint: Chokepoint) -> tuple[pd.DataFrame, str]:
    """Search a widening time window until real articles are found.

    Many chokepoints genuinely have no matching English-language coverage in
    a rolling 24-hour window on a given day -- that's thin data, not a
    broken fetch. Rather than giving up after one narrow attempt, this
    escalates through longer windows (see ARTICLE_TIMESPAN_LADDER) and
    reports which window actually produced results, so a quiet news day is
    distinguishable from an actual failure.
    """
    session = _session()
    widest_window = ARTICLE_TIMESPAN_LADDER[-1]
    for timespan in ARTICLE_TIMESPAN_LADDER:
        articles = _fetch_articles_for_timespan(session, chokepoint, timespan)
        if articles.empty or "title" not in articles:
            continue
        articles = score_articles(articles, chokepoint)
        if articles.empty:
            continue
        normalised = _normalise_article_frame(articles)
        if normalised is None:
            raise LiveDataError("Live GDELT article data did not match the expected format.")
        return normalised, timespan
    return pd.DataFrame(columns=ARTICLE_COLUMNS), widest_window


def _article_cache_name(chokepoint: Chokepoint) -> str:
    return f"articles_{chokepoint.key}.csv"


def _load_article_cache(chokepoint: Chokepoint) -> tuple[pd.DataFrame, dict[str, str]] | None:
    path = CACHE_DIRECTORY / _article_cache_name(chokepoint)
    if not path.exists():
        return None
    try:
        raw = pd.read_csv(path)
    except Exception:
        LOGGER.exception("Could not load cached articles for %s", chokepoint.key)
        return None
    normalised = _normalise_article_frame(raw)
    if normalised is None:
        return None
    normalised = score_articles(normalised, chokepoint)
    if normalised.empty:
        return None
    return normalised, _read_metadata(f"articles_{chokepoint.key}.json")


def _legacy_article_snapshot(chokepoint: Chokepoint) -> tuple[pd.DataFrame, dict[str, str]] | None:
    if chokepoint.key != "hormuz":
        return None
    path = Path(__file__).with_name("gdelt_sentiment.csv")
    if not path.exists():
        return None
    try:
        raw = pd.read_csv(path)
    except Exception:
        LOGGER.exception("Could not load legacy article fallback")
        return None
    normalised = _normalise_article_frame(raw)
    if normalised is None:
        return None
    normalised = score_articles(normalised, chokepoint)
    if normalised.empty:
        return None
    fetched_at = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
    return normalised, _status("local", fetched_at, "Showing the bundled Hormuz/Iran article snapshot; live data is unavailable.")


def load_articles(chokepoint: Chokepoint, force_offline: bool = False, bundled_only: bool = False) -> tuple[pd.DataFrame, dict[str, str]]:
    """Return live articles, with per-chokepoint cache and local fallback.

    ``bundled_only`` (replay mode) skips live and cached data and uses only
    the bundled snapshot, so replayed scores match the replayed date.

    A live fetch that genuinely finds nothing (even at the widest search
    window) is NOT cached -- writing an empty result would silently destroy
    a previously-good cache the next time this chokepoint has a quiet news
    day. In that case we fall through to cache/legacy exactly as if the
    fetch had failed outright.
    """
    if bundled_only:
        local = _legacy_article_snapshot(chokepoint)
        if local:
            return local
        raise LiveDataError(f"No bundled article data is available for {chokepoint.name}.")
    if not force_offline:
        try:
            articles, window = _fetch_live_articles(chokepoint)
            if not articles.empty:
                articles.to_csv(_cache_path(_article_cache_name(chokepoint)), index=False)
                metadata = _status("live", _now(), f"Live GDELT article data loaded ({window} window).")
                _write_metadata(f"articles_{chokepoint.key}.json", **{k: v for k, v in metadata.items() if k != "scope"})
                return articles, metadata
            LOGGER.info("No live articles found for %s even at the widest search window (%s); trying fallback.", chokepoint.key, window)
        except (requests.RequestException, LiveDataError):
            LOGGER.exception("Live article fetch failed for %s; attempting fallback", chokepoint.key)
    cached = _load_article_cache(chokepoint)
    if cached:
        articles, metadata = cached
        return articles, _status("cache", metadata.get("fetched_at", "an unknown time"), f"Showing cached articles for {chokepoint.name}; live refresh is unavailable.")
    local = _legacy_article_snapshot(chokepoint)
    if local:
        return local
    raise LiveDataError(f"No compatible cached or local article data is available for {chokepoint.name}.")


# --- replay mode (issue #35) -----------------------------------------------------

REPLAY_DIRECTORY = Path(__file__).with_name("data") / "replay"


def available_replays() -> list[str]:
    """Dates (YYYY-MM-DD) with a saved replay snapshot, newest first."""
    if not REPLAY_DIRECTORY.exists():
        return []
    return sorted((path.stem for path in REPLAY_DIRECTORY.glob("*.json")), reverse=True)


def load_replay(day: str) -> tuple[pd.DataFrame, dict[str, str]]:
    """Load a saved day of chokepoint events (built by scripts/build_history.py --replay-date).

    The status carries the day's global event count, so coverage anomalies are
    computed exactly as they would have been live, and source "replay" tells
    route scoring to use only bundled articles.
    """
    metadata = json.loads((REPLAY_DIRECTORY / f"{day}.json").read_text(encoding="utf-8"))
    raw = pd.read_csv(REPLAY_DIRECTORY / f"{day}_events.csv.gz", dtype={"EventCode": str, "EventBaseCode": str, "EventRootCode": str})
    events = _normalise_event_frame(raw)
    if events is None:
        raise LiveDataError(f"The {day} replay snapshot did not match the expected format.")
    status = _status("replay", f"{day}T23:59:59+00:00", f"Replaying saved GDELT events from {day}.", scope="")
    status["global_events"] = str(metadata["global_events"])
    return events, status
