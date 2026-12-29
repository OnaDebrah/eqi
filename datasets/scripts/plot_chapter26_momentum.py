"""Plot the private eleven-ETF time-series-momentum baseline comparison."""

from __future__ import annotations

import csv
from datetime import datetime
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / "datasets" / "private"
os.environ.setdefault("MPLCONFIGDIR", str(PRIVATE / "matplotlib-cache"))
os.environ.setdefault("MPL_IGNORE_SYSTEM_FONTS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

RESULTS = PRIVATE / "multiasset-tsmom-eleven-etfs-v1"
OUTPUT = RESULTS / "chapter26_multiasset_tsmom_nav_drawdown.png"


def main() -> int:
    rows = [
        row for row in csv.DictReader((RESULTS / "monthly_strategy_returns.csv").open(newline=""))
        if row["cost_bps_per_dollar_traded"] == "10"
    ]
    series = {}
    for row in rows:
        series.setdefault(row["strategy"], []).append(row)

    fig, (wealth_ax, dd_ax) = plt.subplots(
        2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]},
    )
    colors = {"equal_weight_buy_hold": "#355C7D", "12m_tsmom_equal_weight_active": "#C06C49"}
    labels = {"equal_weight_buy_hold": "Equal-weight buy-and-hold", "12m_tsmom_equal_weight_active": "12-month time-series momentum"}
    for strategy, data in series.items():
        dates = [datetime.strptime(row["month"] + "-01", "%Y-%m-%d") for row in data]
        wealth = 1.0
        peak = 1.0
        nav = []
        drawdown = []
        for row in data:
            wealth *= 1 + float(row["net_return"])
            peak = max(peak, wealth)
            nav.append(wealth)
            drawdown.append(wealth / peak - 1)
        wealth_ax.plot(dates, nav, label=labels[strategy], color=colors[strategy], linewidth=1.8)
        dd_ax.plot(dates, drawdown, label=labels[strategy], color=colors[strategy], linewidth=1.3)

    for ax in (wealth_ax, dd_ax):
        ax.axvline(datetime(2016, 1, 1), color="#555555", linestyle="--", linewidth=1)
        ax.grid(True, alpha=0.25)
    wealth_ax.set_title("Chapter 26 — multi-asset time-series momentum illustration")
    wealth_ax.set_ylabel("Growth of 1.0")
    wealth_ax.legend(frameon=False, loc="upper left")
    wealth_ax.text(datetime(2016, 4, 1), wealth_ax.get_ylim()[1] * 0.9, "2016 chronological window", color="#555555", fontsize=9)
    dd_ax.set_ylabel("Drawdown")
    dd_ax.set_xlabel("Month")
    dd_ax.xaxis.set_major_locator(mdates.YearLocator(2))
    dd_ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.text(
        0.01, 0.01,
        "11 ETF proxies; 10 bp per dollar traded; zero cash return. Retrospective adjusted data; illustrative, not point-in-time.",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUTPUT, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved private illustration: {OUTPUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
