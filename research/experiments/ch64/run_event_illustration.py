"""Descriptive close-to-close event-time illustration around 2022-23 Fed hikes."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SNAPSHOT = ROOT / "datasets/raw/market-pilot-20261212T152702Z"
OUT = Path(__file__).resolve().parent / "event_illustration"
EVENTS = Path(__file__).resolve().parent / "event_dates.csv"
FILES = {
    "SPY": "01_yahoo_finance_yfinance_SPY.json",
    "TLT": "06_yahoo_finance_yfinance_TLT.json",
}
WINDOW = range(-5, 6)


def load_close(filename: str) -> pd.Series:
    bars = json.loads((SNAPSHOT / filename).read_text())["payload"]["bars"]
    frame = pd.DataFrame(bars)
    dates = pd.to_datetime(frame["t"], utc=True).dt.tz_convert("America/New_York").dt.date
    values = pd.to_numeric(frame["Adj Close"], errors="coerce")
    series = pd.Series(values.to_numpy(dtype=float), index=pd.Index(dates, name="date"))
    return series[~series.index.duplicated(keep="last")].dropna().sort_index()


def main() -> None:
    events = pd.read_csv(EVENTS, parse_dates=["announcement_date"])
    curves: dict[str, dict[str, list[float]]] = {}
    event_rows: list[dict] = []
    summaries: dict[str, dict] = {}

    for symbol, filename in FILES.items():
        close = load_close(filename)
        dates = list(close.index)
        positions = {date: idx for idx, date in enumerate(dates)}
        paths = {int(offset): [] for offset in WINDOW}
        for event in events.itertuples(index=False):
            date = event.announcement_date.date()
            if date not in positions:
                raise ValueError(f"Event date {date} is not a trading observation for {symbol}")
            idx = positions[date]
            if idx < 6 or idx + 5 >= len(close):
                raise ValueError(f"Insufficient prices around event {date} for {symbol}")
            base = float(close.iloc[idx - 1])  # prior close, before announcement day
            row = {"symbol": symbol, "announcement_date": str(date), "decision": event.decision,
                   "change_bps": int(event.change_bps)}
            for offset in WINDOW:
                value = float(close.iloc[idx + offset]) / base - 1.0
                paths[int(offset)].append(value)
                row[f"cumret_t{offset:+d}"] = value
            event_rows.append(row)
        curves[symbol] = {"mean": [float(np.mean(paths[k])) for k in WINDOW],
                          "p10": [float(np.quantile(paths[k], 0.10)) for k in WINDOW],
                          "p90": [float(np.quantile(paths[k], 0.90)) for k in WINDOW]}
        at_plus_1 = np.asarray(paths[1]); at_plus_5 = np.asarray(paths[5])
        summaries[symbol] = {
            "n_events": int(len(events)),
            "mean_cumret_t_plus_1": float(at_plus_1.mean()),
            "median_cumret_t_plus_1": float(np.median(at_plus_1)),
            "mean_cumret_t_plus_5": float(at_plus_5.mean()),
            "median_cumret_t_plus_5": float(np.median(at_plus_5)),
            "event_level_p10_t_plus_5": float(np.quantile(at_plus_5, 0.10)),
            "event_level_p90_t_plus_5": float(np.quantile(at_plus_5, 0.90)),
        }

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "event_paths.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(event_rows[0]))
        writer.writeheader(); writer.writerows(event_rows)

    fig, axes = plt.subplots(2, 1, figsize=(7.1, 5.3), sharex=True)
    x = np.asarray(list(WINDOW))
    colors = {"SPY": "#0072B2", "TLT": "#D55E00"}
    for ax, symbol in zip(axes, FILES):
        per_event = [row for row in event_rows if row["symbol"] == symbol]
        for row in per_event:
            y = [row[f"cumret_t{k:+d}"] * 100 for k in WINDOW]
            ax.plot(x, y, color=colors[symbol], alpha=0.16, linewidth=0.8)
        mean = np.asarray(curves[symbol]["mean"]) * 100
        p10 = np.asarray(curves[symbol]["p10"]) * 100
        p90 = np.asarray(curves[symbol]["p90"]) * 100
        ax.fill_between(x, p10, p90, color=colors[symbol], alpha=0.12,
                        label="10th–90th percentile across 11 events")
        ax.plot(x, mean, color=colors[symbol], linewidth=2.2, label="Mean cumulative return")
        ax.axhline(0, color="#555555", linewidth=0.7)
        ax.axvline(0, color="#555555", linestyle="--", linewidth=0.8)
        ax.set_ylabel("Cumulative return (%)")
        ax.set_title(symbol, loc="left", fontsize=10, fontweight="bold")
        ax.grid(alpha=0.2); ax.legend(frameon=False, fontsize=7, loc="best")
    axes[-1].set_xlabel("Trading sessions relative to FOMC rate-hike announcement (t = 0)")
    axes[-1].set_xticks(list(WINDOW))
    fig.suptitle("ETF returns around the 2022–2023 tightening announcements", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / "fomc_event_paths.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)

    table = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"ETF & Events & Mean return $[0,+1]$ (\%) & Mean return $[0,+5]$ (\%) & Event p10--p90 $[0,+5]$ (\%) " + r"\\",
             r"\midrule"]
    for symbol, stats in summaries.items():
        dispersion = f"[{100 * stats['event_level_p10_t_plus_5']:.1f}, {100 * stats['event_level_p90_t_plus_5']:.1f}]"
        table.append(f"{symbol} & {stats['n_events']} & {100 * stats['mean_cumret_t_plus_1']:.2f} & "
                     f"{100 * stats['mean_cumret_t_plus_5']:.2f} & {dispersion} " + r"\\")
    table.extend([r"\bottomrule", r"\end{tabular}"])
    (OUT / "event_summary_table.tex").write_text("\n".join(table) + "\n")

    metrics = {
        "experiment_id": "C64-MKT-EVENT-01",
        "status": "descriptive_market_event_time_illustration_not_causal_estimation",
        "price_snapshot": "market-pilot-20261212T152702Z",
        "price_provider": "Yahoo Finance adjusted daily close",
        "assets": list(FILES),
        "event_dates_file": str(EVENTS.relative_to(ROOT)),
        "event_source": "https://www.federalreserve.gov/fomc/fundsrate.htm",
        "number_of_events": int(len(events)),
        "event_dates": [str(x.date()) for x in events["announcement_date"]],
        "window_trading_sessions": [-5, 5],
        "reference_price": "Adjusted close on the session immediately before the rate-hike announcement date.",
        "outcomes": "Cumulative close-to-close adjusted returns by trading-session offset; t=0 includes the entire announcement date.",
        "results": summaries,
        "limitations": [
            "Rate-hike announcements are endogenous responses to macroeconomic conditions and are not random treatments.",
            "The change in the target rate is not the policy surprise; expectations and forward guidance are not measured.",
            "Daily bars mix pre-announcement and post-announcement trading on t=0 and include other news.",
            "Eleven events from one tightening cycle are dependent and do not support broad causal inference.",
            "Adjusted closes are retrospective; the event-time plot is descriptive, not an abnormal-return causal estimate.",
        ],
    }
    (OUT / "event_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    inputs = [SNAPSHOT / filename for filename in FILES.values()] + [EVENTS, Path(__file__)]
    manifest = {
        "experiment_id": metrics["experiment_id"],
        "inputs": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        "outputs": {name: hashlib.sha256((OUT / name).read_bytes()).hexdigest()
                    for name in ("event_paths.csv", "event_summary_table.tex", "event_metrics.json", "fomc_event_paths.pdf")},
    }
    (OUT / "event_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"experiment_id": metrics["experiment_id"], "events": len(events), "results": summaries}, indent=2))


if __name__ == "__main__":
    main()
