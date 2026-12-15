"""Render docs/event_study.png for the README from the bundled validation results.

    python scripts/plot_validation.py
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from validation import event_study, incidents  # noqa: E402


def main() -> None:
    study = event_study()
    series = study["series"]
    dates = pd.to_datetime(series.index)
    fig, ax = plt.subplots(figsize=(10, 4), dpi=150)
    for _, row in incidents().query("chokepoint == 'hormuz'").iterrows():
        ax.axvline(pd.to_datetime(row["date"]), color="#f59e0b", linewidth=1.2, alpha=0.8)
    ax.plot(dates, series["others_median"], color="#94a3b8", linestyle="--", linewidth=1.5, label="Median of other 7 chokepoints")
    ax.plot(dates, series["score"], color="#dc2626", linewidth=2.5, marker="o", markersize=4, label="Strait of Hormuz")
    ax.plot([], [], color="#f59e0b", linewidth=1.2, label="Sourced vessel attack")
    ax.set_ylabel("Daily risk score (event + coverage anomaly)")
    ax.set_title(
        f"Hormuz scores {study['score']['difference']:+.1f} points on attack days (+1 day), "
        f"p = {study['score']['p_value']:.2f}; 1–20 Aug 2026",
        fontsize=11, loc="left",
    )
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    fig.tight_layout()
    output = ROOT / "docs" / "event_study.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
