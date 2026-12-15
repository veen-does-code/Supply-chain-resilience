"""Build per-chokepoint daily history from GDELT 1.0 daily Event exports.

The history powers coverage baselines (issue #24), threshold calibration
(issue #25), the event study (issue #26), the market comparison (issue #27),
the weight sensitivity analysis (issue #28) and the demo replay snapshot
(issue #35). Events are selected with exactly the same ``filter_events()``
the live app uses, so historical and live scores are built the same way.

Run ``python scripts/build_history.py --help`` to rebuild or extend it.
"""

from __future__ import annotations

from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from live_gdelt import filter_events
from risk_model import conflict_indicator, normalise_goldstein, normalise_tone
from routes import CHOKEPOINTS


# GDELT 1.0 daily files have 58 columns (2.0 has 61): ActionGeo type,
# country, lat and long sit at 49/51/53/54 and SOURCEURL at 57.
GDELT1_USECOLS = [0, 1, 6, 7, 16, 17, 26, 27, 28, 29, 30, 31, 32, 33, 34, 49, 51, 53, 54, 57]
GDELT1_COLUMNS = [
    "GLOBALEVENTID", "SQLDATE", "Actor1Name", "Actor1CountryCode", "Actor2Name", "Actor2CountryCode",
    "EventCode", "EventBaseCode", "EventRootCode", "QuadClass", "GoldsteinScale", "NumMentions",
    "NumSources", "NumArticles", "AvgTone", "ActionGeo_Type", "ActionGeo_CountryCode",
    "ActionGeo_Lat", "ActionGeo_Long", "SOURCEURL",
]
_TEXT_COLUMNS = {"Actor1Name", "Actor1CountryCode", "Actor2Name", "Actor2CountryCode", "EventCode",
                 "EventBaseCode", "EventRootCode", "ActionGeo_CountryCode", "SOURCEURL"}

DAILY_COLUMNS = [
    "date", "chokepoint", "events", "mentions", "global_events",
    "goldstein_risk", "tone_risk", "conflict_share", "avg_goldstein", "avg_tone",
]


def read_daily_export(path: Path) -> pd.DataFrame:
    """Read the columns this project uses from a GDELT 1.0 daily export zip."""
    with zipfile.ZipFile(path) as archive, archive.open(archive.namelist()[0]) as stream:
        frame = pd.read_csv(
            stream, sep="\t", header=None, names=GDELT1_COLUMNS, usecols=GDELT1_USECOLS,
            dtype={column: str for column in _TEXT_COLUMNS}, low_memory=False,
        )
    for column in ("QuadClass", "GoldsteinScale", "NumMentions", "NumSources", "NumArticles", "AvgTone",
                   "ActionGeo_Type", "ActionGeo_Lat", "ActionGeo_Long"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    total = float(weights.sum())
    return float((values * weights).sum() / total) if total > 0 else float(values.mean())


def daily_chokepoint_stats(events: pd.DataFrame, day: str) -> list[dict]:
    """One row per chokepoint: volume, global volume and mention-weighted component means."""
    rows = []
    for chokepoint in CHOKEPOINTS.values():
        selected = filter_events(events, chokepoint)
        goldstein = normalise_goldstein(selected["GoldsteinScale"])
        tone = normalise_tone(selected["AvgTone"])
        conflict = conflict_indicator(selected["QuadClass"])
        valid = goldstein.notna() & tone.notna() & conflict.notna()
        mentions = pd.to_numeric(selected["NumMentions"], errors="coerce").fillna(0).clip(lower=0)[valid]
        rows.append({
            "date": day,
            "chokepoint": chokepoint.key,
            "events": int(len(selected)),
            "mentions": int(mentions.sum()),
            "global_events": int(len(events)),
            "goldstein_risk": _weighted_mean(goldstein[valid], mentions) if valid.any() else np.nan,
            "tone_risk": _weighted_mean(tone[valid], mentions) if valid.any() else np.nan,
            "conflict_share": _weighted_mean(conflict[valid], mentions) if valid.any() else np.nan,
            "avg_goldstein": float(selected["GoldsteinScale"].mean()) if len(selected) else np.nan,
            "avg_tone": float(selected["AvgTone"].mean()) if len(selected) else np.nan,
        })
    return rows


def chokepoint_events(events: pd.DataFrame) -> pd.DataFrame:
    """Rows relevant to at least one chokepoint (used for the replay snapshot)."""
    keep = pd.Series(False, index=events.index)
    for chokepoint in CHOKEPOINTS.values():
        keep.loc[filter_events(events, chokepoint).index] = True
    return events[keep].copy()


def day_from_filename(path: Path) -> str:
    stamp = path.name.split(".", 1)[0]
    return f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}"
