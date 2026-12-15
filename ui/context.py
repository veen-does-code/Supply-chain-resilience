"""Shared state passed from app.py to each tab renderer, plus small UI helpers."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import streamlit as st

from routes import Chokepoint


@dataclass(frozen=True)
class RouteContext:
    start: str
    end: str
    variant: str
    variants: dict[str, list[Chokepoint]]
    route: list[Chokepoint]
    route_label: str
    all_events: pd.DataFrame
    event_status: dict[str, str]
    offline: bool
    result: dict
    successful: list[dict]
    route_score: float
    category: str
    trend_history: pd.DataFrame
    forecast: dict | None


def risk_status(category: str) -> None:
    message = f"Risk level: {category}"
    if category == "HIGH":
        st.error(message)
    elif category == "MEDIUM":
        st.warning(message)
    else:
        st.success(message)


def route_path_label(start: str, route: list, end: str) -> str:
    return " → ".join([start, *[item.name for item in route], end])
