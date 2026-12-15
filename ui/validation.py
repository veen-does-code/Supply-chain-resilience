"""Validation tab: event study, market comparison and weight sensitivity (issues #26-#28)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.context import RouteContext
from validation import event_study, incidents, market_comparison, route_sensitivity, weight_sensitivity


def _p(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def render(ctx: RouteContext) -> None:
    st.subheader("Does the score track reality?")
    st.caption(
        "Three checks on the bundled daily history (1–20 Aug 2026, 8 chokepoints), scored with the same formula "
        "as the live app. The window is short, so read these as indicative: every result shows its sample size "
        "or a permutation p-value."
    )

    study = event_study()
    if study:
        st.markdown("#### 1. Event study: Strait of Hormuz around sourced vessel attacks")
        series = study["series"]
        figure = go.Figure()
        figure.add_scatter(x=series.index, y=series["score"], name="Hormuz score", mode="lines+markers", line=dict(color="#dc2626", width=3))
        figure.add_scatter(x=series.index, y=series["others_median"], name="Median of other 7 chokepoints", mode="lines", line=dict(color="#94a3b8", dash="dash"))
        for _, row in incidents().query("chokepoint == 'hormuz'").iterrows():
            figure.add_vline(x=row["date"], line_color="#f59e0b", line_width=1)
        figure.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Daily score (event + anomaly)", legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(figure, width="stretch")
        rows = [
            {"Component": name, "Attack days (+1 day)": study[key]["window_mean"], "Other days": study[key]["other_mean"],
             "Difference": study[key]["difference"], "Permutation p": _p(study[key]["p_value"])}
            for name, key in [("Daily score", "score"), ("Event risk", "event_score"), ("Coverage anomaly", "anomaly_score"), ("Conflict share", "conflict_share")]
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, column_config={
            column: st.column_config.NumberColumn(format="%.2f") for column in ("Attack days (+1 day)", "Other days", "Difference")
        })
        st.caption(
            f"Amber lines: sourced attacks (see `data/incidents.csv`). {study['window_days']} of {study['days']} days fall in "
            f"an attack window. Hormuz is above the other chokepoints' median on {study['above_others_median_share']:.0%} of "
            f"days (mean rank {study['mean_rank']:.1f} of 8). The rise on attack days comes mainly from the coverage anomaly; "
            "event risk alone barely moves, because the whole window sits inside an ongoing crisis."
        )
        with st.expander("Sourced incidents"):
            st.dataframe(incidents(), width="stretch", hide_index=True, column_config={"source": st.column_config.LinkColumn("Source", display_text="Open")})

    market = market_comparison()
    if market and "abs_return" in market:
        st.markdown("#### 2. Market check: Hormuz score vs Brent crude")
        joined = market["joined"]
        figure = go.Figure()
        figure.add_scatter(x=joined.index, y=joined["score"], name="Hormuz score", yaxis="y1", line=dict(color="#dc2626"))
        figure.add_bar(x=joined.index, y=100 * joined["abs_return"], name="Brent |daily return| %", yaxis="y2", marker_color="#38bdf8", opacity=0.5)
        figure.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25),
                             yaxis=dict(title="Score"), yaxis2=dict(title="|return| %", overlaying="y", side="right"))
        st.plotly_chart(figure, width="stretch")
        same, nxt = market["abs_return"], market["next_abs_return"]
        st.write(
            f"Same-day correlation with Brent's absolute daily move: **r = {same['pearson_r']:.2f}** (p = {same['p_value']:.2f}). "
            f"With the *next* day's move: r = {nxt['pearson_r']:.2f} (p = {nxt['p_value']:.2f}). Over {market['n']} trading days, "
            "the score moves with the market but does not lead it."
        )
        st.caption("Brent: EIA daily spot prices via the datasets/oil-prices project (`data/brent_daily.csv`).")

    sensitivity = weight_sensitivity()
    if not sensitivity.empty:
        st.markdown("#### 3. Weight sensitivity: each weight ×0.8 and ×1.2")
        st.dataframe(sensitivity, width="stretch", hide_index=True, column_config={
            "category_agreement": st.column_config.NumberColumn("Same category", format="percent"),
            "mean_daily_rank_correlation": st.column_config.NumberColumn("Daily ranking ρ", format="%.3f"),
            "max_score_change": st.column_config.NumberColumn("Max score change", format="%.2f"),
        })
        st.caption(
            f"Across all ±20% changes, at least {sensitivity['category_agreement'].min():.0%} of chokepoint-days keep their "
            f"category and daily rankings stay at ρ ≥ {sensitivity['mean_daily_rank_correlation'].min():.3f}, so conclusions "
            "do not hinge on the exact weights. Thresholds are recalibrated for each weight set."
        )
        current = route_sensitivity(ctx.successful)
        if not current.empty:
            stable = (current["category"] == current.loc[0, "category"]).mean()
            st.write(
                f"For the **current route** (including the sentiment weight, which history cannot test), "
                f"{stable:.0%} of weight variants give the same category ({current.loc[0, 'category']}); scores range "
                f"{current['route_score'].min():.1f}–{current['route_score'].max():.1f}."
            )
