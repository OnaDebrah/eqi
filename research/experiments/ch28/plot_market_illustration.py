"""Build the private-data SPY/IVV descriptive illustration for Chapter 28."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np
ROOT = Path(__file__).resolve().parents[3]
MPL_CACHE = ROOT / "datasets/private/matplotlib-cache"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PANEL = ROOT / "datasets/private/market-returns-market-pilot-20261212T162009Z-yahoo-only"
OUTPUT = Path(__file__).resolve().parent / "figures/market_spy_ivv.pdf"
COST_OUTPUT = Path(__file__).resolve().parent / "figures/market_spy_ivv_cost_sensitivity.pdf"
WALKFORWARD = ROOT / "datasets/private/chapter28-structural-walkforward-v1/strategy_summary.csv"


def load(symbol: str) -> pd.Series:
    path = PANEL / f"{symbol.lower()}_daily_returns.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    values = {
        pd.Timestamp(row["date"]): float(row["yahoo_adj_close_total_return_basis"])
        for row in rows
        if row["yahoo_adj_close_total_return_basis"]
    }
    return pd.Series(values, name=symbol).sort_index()


def main() -> None:
    data = pd.concat([load("SPY"), load("IVV")], axis=1, join="inner").dropna()
    normalized = 100 * data / data.iloc[0]
    log_ratio = np.log(data["IVV"]) - np.log(data["SPY"])

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (price_ax, ratio_ax) = plt.subplots(
        2, 1, figsize=(10.2, 6.4), sharex=True,
        gridspec_kw={"height_ratios": [1.35, 1]},
    )
    price_ax.plot(normalized.index, normalized["SPY"], label="SPY", color="#1f5a94", linewidth=1.5)
    price_ax.plot(normalized.index, normalized["IVV"], label="IVV", color="#d16a28", linewidth=1.5)
    price_ax.set_ylabel("Total-return index\n(first date = 100)")
    price_ax.legend(frameon=False, ncol=2, loc="upper left")
    price_ax.set_title("SPY and IVV: same benchmark, but a sample-sensitive price relation")

    ratio_ax.plot(log_ratio.index, log_ratio, color="#603f8b", linewidth=1.25)
    ratio_ax.axhline(0, color="#555555", linestyle="--", linewidth=0.8)
    ratio_ax.set_ylabel("Log IVV/SPY")
    ratio_ax.set_xlabel("Date")
    ratio_ax.text(
        0.01, 0.04,
        "Ratio shown for description (unit hedge); not a fitted cointegrating spread.",
        transform=ratio_ax.transAxes, fontsize=8, color="#444444",
    )
    fig.text(
        0.01, 0.005,
        "Retrospectively adjusted Yahoo histories; exploratory analysis. The graph is not executable-price evidence.",
        fontsize=8, color="#444444",
    )
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUTPUT.relative_to(ROOT)}")

    with WALKFORWARD.open(newline="") as handle:
        summary = list(csv.DictReader(handle))
    costs = [int(row["cost_bps_per_dollar_traded"]) for row in summary]
    cagrs = [100 * float(row["cagr"]) for row in summary]
    colors = ["#39735a" if value >= 0 else "#b44b47" for value in cagrs]
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    bars = ax.bar([str(cost) for cost in costs], cagrs, color=colors, width=0.65)
    ax.axhline(0, color="#333333", linewidth=0.9)
    ax.set_xlabel("Trading cost (basis points per dollar traded)")
    ax.set_ylabel("Annualized return (%)")
    ax.set_title("SPY/IVV frozen-formation strategy: cost sensitivity")
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, cagrs):
        offset = 0.0015 if value >= 0 else -0.0015
        ax.text(bar.get_x() + bar.get_width() / 2, value + offset, f"{value:.3f}%", ha="center", va="bottom" if value >= 0 else "top", fontsize=8)
    ax.margins(y=0.14)
    fig.tight_layout()
    fig.savefig(COST_OUTPUT, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {COST_OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
