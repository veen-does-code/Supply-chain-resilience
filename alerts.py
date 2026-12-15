"""Threshold alerts for watched routes (issue #36).

``scripts/run_alerts.py`` scores every route in ``alerts.json`` with the same
pipeline as the dashboard and sends a message when a route's category
*rises* (LOW→MEDIUM, LOW→HIGH, MEDIUM→HIGH) since the last run. Falling
categories are recorded silently, so a route that calms down and flares up
again alerts again.

Delivery is via Telegram and/or email (SMTP), configured only through
environment variables, so no secret ever lives in the repository:

    TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
    SMTP_HOST, SMTP_PORT (default 587), SMTP_USER, SMTP_PASSWORD, ALERT_EMAIL_TO, ALERT_EMAIL_FROM

With neither configured, alerts are printed (dry run).
"""

from __future__ import annotations

from dataclasses import dataclass
from email.message import EmailMessage
import json
import os
from pathlib import Path
import smtplib

import requests

LEVELS = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
WATCHLIST_FILE = Path(__file__).with_name("alerts.json")
STATE_FILE = Path(__file__).with_name(".gdelt_cache") / "alert_state.json"


@dataclass(frozen=True)
class WatchedRoute:
    start: str
    end: str
    variant: str | None = None

    @property
    def label(self) -> str:
        return f"{self.start} → {self.end}" + (f" ({self.variant})" if self.variant else "")


def load_watchlist(path: Path = WATCHLIST_FILE) -> list[WatchedRoute]:
    entries = json.loads(path.read_text(encoding="utf-8"))["routes"]
    return [WatchedRoute(entry["start"], entry["end"], entry.get("variant")) for entry in entries]


def load_state(path: Path = STATE_FILE) -> dict[str, str]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def save_state(state: dict[str, str], path: Path = STATE_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")


def evaluate(results: dict[str, dict], previous: dict[str, str]) -> tuple[list[str], dict[str, str]]:
    """Return (alert messages, new state) from route results and the previous categories.

    ``results`` maps a route label to {"category", "score", "worst_chokepoint", "interval"}.
    A route with no category this run keeps its previous state and never alerts.
    """
    messages, state = [], dict(previous)
    for label, result in results.items():
        category = result.get("category")
        if category not in LEVELS:
            continue
        before = previous.get(label)
        if before in LEVELS and LEVELS[category] > LEVELS[before]:
            interval = result.get("interval")
            range_text = f" (90% range {interval[0]:.1f}–{interval[1]:.1f})" if interval else ""
            messages.append(
                f"⚠️ {label}: risk rose {before} → {category}. Score {result['score']:.1f}{range_text}, "
                f"driven by {result.get('worst_chokepoint') or 'n/a'}."
            )
        state[label] = category
    return messages, state


def send_telegram(text: str) -> bool:
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not (token and chat):
        return False
    response = requests.post(f"https://api.telegram.org/bot{token}/sendMessage", data={"chat_id": chat, "text": text}, timeout=15)
    response.raise_for_status()
    return True


def send_email(text: str) -> bool:
    host, to = os.environ.get("SMTP_HOST"), os.environ.get("ALERT_EMAIL_TO")
    if not (host and to):
        return False
    message = EmailMessage()
    message["Subject"] = "Energy route risk alert"
    message["From"] = os.environ.get("ALERT_EMAIL_FROM", os.environ.get("SMTP_USER", "alerts@localhost"))
    message["To"] = to
    message.set_content(text)
    with smtplib.SMTP(host, int(os.environ.get("SMTP_PORT", "587")), timeout=30) as server:
        server.starttls()
        if os.environ.get("SMTP_USER"):
            server.login(os.environ["SMTP_USER"], os.environ.get("SMTP_PASSWORD", ""))
        server.send_message(message)
    return True


def deliver(messages: list[str]) -> str:
    """Send all messages as one notification; returns the channel(s) used."""
    if not messages:
        return "none"
    text = "\n\n".join(messages)
    used = [name for name, sender in (("telegram", send_telegram), ("email", send_email)) if sender(text)]
    if not used:
        print(text)
        return "stdout (dry run)"
    return ", ".join(used)
