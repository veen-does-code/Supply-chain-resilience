"""Evidence tab: the articles behind the sentiment score."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui.context import RouteContext


def render(ctx: RouteContext) -> None:
    successful = ctx.successful

    st.subheader("Source articles used in the score")
    article_frames = [item["articles"].assign(chokepoint=item["chokepoint"].name) for item in successful if not item["articles"].empty]
    if not article_frames:
        st.info("No route-relevant articles are available in this snapshot. Chokepoints may still have event-only scores.")
    else:
        articles = pd.concat(article_frames, ignore_index=True)
        articles["seendate"] = pd.to_datetime(articles["seendate"], errors="coerce")
        st.dataframe(articles[["chokepoint", "seendate", "title", "domain", "sentiment", "sentiment_score", "url"]].sort_values("seendate", ascending=False), width="stretch", hide_index=True, column_config={"url": st.column_config.LinkColumn("Source link", display_text="Open article"), "sentiment_score": st.column_config.NumberColumn("VADER score", format="%.3f")})
