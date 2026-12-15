"""Persistent route-risk history in a local SQLite file (issue #17).

Observations survive browser refreshes and app restarts, so the trend chart
and the experimental forecast can use more than one session's refreshes.
The database lives in the git-ignored ``.gdelt_cache`` folder. On hosts with
ephemeral disks (e.g. Streamlit Community Cloud) it lasts until the app
restarts.
"""

from __future__ import annotations

from contextlib import closing
import logging
from pathlib import Path
import sqlite3

import pandas as pd


LOGGER = logging.getLogger(__name__)
DATABASE_PATH = Path(__file__).with_name(".gdelt_cache") / "route_history.sqlite"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS route_history (
    route       TEXT NOT NULL,
    fetched_at  TEXT NOT NULL,
    risk_score  REAL NOT NULL,
    source      TEXT,
    PRIMARY KEY (route, fetched_at)
)
"""


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute(_SCHEMA)
    return connection


def record_observation(route: str, fetched_at: str, risk_score: float, source: str = "", path: Path | None = None) -> None:
    """Store one observation; a repeated (route, data timestamp) pair is ignored."""
    try:
        with closing(_connect(path or DATABASE_PATH)) as connection, connection:
            connection.execute(
                "INSERT OR IGNORE INTO route_history (route, fetched_at, risk_score, source) VALUES (?, ?, ?, ?)",
                (route, fetched_at, float(risk_score), source),
            )
    except sqlite3.Error:
        LOGGER.exception("Could not record route history")


def load_history(route: str, limit: int = 500, path: Path | None = None) -> pd.DataFrame:
    """Return a route's observations in time order (oldest first)."""
    empty = pd.DataFrame(columns=["route", "fetched_at", "risk_score", "source"])
    try:
        with closing(_connect(path or DATABASE_PATH)) as connection:
            frame = pd.read_sql_query(
                "SELECT route, fetched_at, risk_score, source FROM route_history "
                "WHERE route = ? ORDER BY fetched_at DESC LIMIT ?",
                connection, params=(route, limit),
            )
    except (sqlite3.Error, pd.errors.DatabaseError):
        LOGGER.exception("Could not load route history")
        return empty
    return frame.iloc[::-1].reset_index(drop=True)
