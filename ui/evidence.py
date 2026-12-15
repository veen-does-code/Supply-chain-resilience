"""Evidence tab: the events and articles behind each chokepoint score (issue #34)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from risk_model import top_driving_events
from ui.context import RouteContext


def render(ctx: RouteContext) -> None:
    successful = ctx.successful

    st.subheader("Events driving the score")
    st.caption(
        "Top events by share of each chokepoint's mention-weighted event risk. QuadClass 3–4 (verbal or material "
        "conflict) add the conflict component; Goldstein and tone add the rest."
    )
    any_events = False
    for item in successful:
        drivers = top_driving_events(item["events"])
        if drivers.empty:
            continue
        any_events = True
        with st.expander(f"{item['chokepoint'].name} — {item['score']['event_count']:,} events", expanded=len(successful) == 1):
            st.dataframe(drivers, width="stretch", hide_index=True, column_config={
                "contribution": st.column_config.ProgressColumn("Share of event risk", format="percent", min_value=0, max_value=float(max(drivers["contribution"].max(), 0.01))),
                "event_type": "Event type (CAMEO)",
                "actors": "Actors",
                "GoldsteinScale": st.column_config.NumberColumn("Goldstein", format="%.1f"),
                "AvgTone": st.column_config.NumberColumn("Tone", format="%.1f"),
                "NumMentions": "Mentions",
                "SOURCEURL": st.column_config.LinkColumn("Source", display_text="Open"),
            })
    if not any_events:
        st.info("No events are available for this route in this snapshot.")

    st.subheader("Source articles used in the score")
    article_frames = [item["articles"].assign(chokepoint=item["chokepoint"].name) for item in successful if not item["articles"].empty]
    if not article_frames:
        st.info("No route-relevant articles are available in this snapshot. Chokepoints may still have event-only scores.")
    else:
        articles = pd.concat(article_frames, ignore_index=True)
        articles["seendate"] = pd.to_datetime(articles["seendate"], errors="coerce")
        st.dataframe(articles[["chokepoint", "seendate", "title", "domain", "sentiment", "sentiment_score", "url"]].sort_values("seendate", ascending=False), width="stretch", hide_index=True, column_config={"url": st.column_config.LinkColumn("Source link", display_text="Open article"), "sentiment_score": st.column_config.NumberColumn("VADER score", format="%.3f")})
