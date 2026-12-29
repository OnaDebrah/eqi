"""Compare preselected structural pair hypotheses on Yahoo histories."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
import warnings

import numpy as np
from statsmodels.tsa.stattools import coint

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PANEL = "market-returns-market-pilot-20261212T162009Z-yahoo-only"
PAIRS = (
    ("SPY", "IVV"), ("SPY", "VOO"), ("IVV", "VOO"),
    ("GOOG", "GOOGL"), ("XOM", "CVX"), ("WMT", "TGT"),
    ("JPM", "BAC"), ("EWA", "EWC"), ("EEM", "VWO"),
)
WINDOWS = {
    "all_available": (None, None),
    "2011_2015": ("2011-01-01", "2015-12-31"),
    "2016_2020": ("2016-01-01", "2020-12-31"),
    "2021_2026": ("2021-01-01", "2026-12-11"),
}


def load_prices(panel: Path, symbol: str) -> dict[str, float]:
    path = panel / f"{symbol.lower()}_daily_returns.csv"
    with path.open(newline="") as handle:
        return {
            row["date"]: float(row["yahoo_adj_close_total_return_basis"])
            for row in csv.DictReader(handle)
            if row["yahoo_adj_close_total_return_basis"]
        }


def load_field(panel: Path, symbol: str, field: str) -> dict[str, float]:
    path = panel / f"{symbol.lower()}_daily_returns.csv"
    with path.open(newline="") as handle:
        return {
            row["date"]: float(row[field])
            for row in csv.DictReader(handle)
            if row[field]
        }


def bh_qvalues(pvalues: list[float]) -> list[float]:
    order = sorted(range(len(pvalues)), key=pvalues.__getitem__)
    qvalues = [1.0] * len(pvalues)
    running = 1.0
    for index in range(len(order) - 1, -1, -1):
        original = order[index]
        running = min(running, pvalues[original] * len(order) / (index + 1))
        qvalues[original] = min(1.0, running)
    return qvalues


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", default=DEFAULT_PANEL)
    args = parser.parse_args()
    panel = ROOT / "datasets/private" / args.panel
    symbols = sorted({symbol for pair in PAIRS for symbol in pair})
    prices = {symbol: load_prices(panel, symbol) for symbol in symbols}
    rows: list[dict[str, object]] = []

    for left, right in PAIRS:
        dates = sorted(set(prices[left]) & set(prices[right]))
        for window, bounds in WINDOWS.items():
            start, end = bounds
            sample = [day for day in dates if (start is None or day >= start) and (end is None or day <= end)]
            if len(sample) < 100:
                continue
            y = np.log([prices[left][day] for day in sample])
            x = np.log([prices[right][day] for day in sample])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    statistic, pvalue, critical = coint(y, x, trend="c", autolag="aic")
                    status = "ok"
                except Exception as exc:  # noqa: BLE001
                    statistic, pvalue, critical, status = None, 1.0, [None, None, None], type(exc).__name__
            row = {
                "left": left,
                "right": right,
                "window": window,
                "start": sample[0],
                "end": sample[-1],
                "observations": len(sample),
                "return_correlation": float(np.corrcoef(np.diff(y), np.diff(x))[0, 1]),
                "eg_statistic": float(statistic) if statistic is not None else None,
                "eg_pvalue": float(pvalue),
                "critical_5pct": float(critical[1]) if critical[1] is not None else None,
                "status": status,
                "warnings": "; ".join(str(item.message) for item in caught),
            }
            rows.append(row)

    full_rows = [row for row in rows if row["window"] == "all_available"]
    qvalues = bh_qvalues([float(row["eg_pvalue"]) for row in full_rows])
    for row, qvalue in zip(full_rows, qvalues):
        row["bh_qvalue_full_pair_family"] = qvalue
        row["bh_5pct_selected"] = qvalue <= 0.05
    for row in rows:
        row.setdefault("bh_qvalue_full_pair_family", None)
        row.setdefault("bh_5pct_selected", None)

    output = ROOT / "datasets/private/chapter28-structural-pair-scan-v1"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "pair_window_diagnostics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    sensitivity: list[dict[str, object]] = []
    for series_name, field in (
        ("split_adjusted_close_price_return", "yahoo_close_split_adjusted"),
        ("adjusted_close_total_return", "yahoo_adj_close_total_return_basis"),
    ):
        left_values = load_field(panel, "SPY", field)
        right_values = load_field(panel, "IVV", field)
        dates = sorted(set(left_values) & set(right_values))
        for window, bounds in WINDOWS.items():
            start, end = bounds
            sample = [day for day in dates if (start is None or day >= start) and (end is None or day <= end)]
            if len(sample) < 100:
                continue
            y = np.log([left_values[day] for day in sample])
            x = np.log([right_values[day] for day in sample])
            for deterministic in ("c", "ct"):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    try:
                        statistic, pvalue, critical = coint(y, x, trend=deterministic, autolag="aic")
                        status = "ok"
                    except Exception as exc:  # noqa: BLE001
                        statistic, pvalue, critical, status = None, 1.0, [None, None, None], type(exc).__name__
                sensitivity.append({
                    "pair": "SPY/IVV",
                    "series": series_name,
                    "window": window,
                    "start": sample[0],
                    "end": sample[-1],
                    "observations": len(sample),
                    "return_correlation": float(np.corrcoef(np.diff(y), np.diff(x))[0, 1]),
                    "deterministic_terms": deterministic,
                    "eg_statistic": float(statistic) if statistic is not None else None,
                    "eg_pvalue": float(pvalue),
                    "critical_5pct": float(critical[1]) if critical[1] is not None else None,
                    "status": status,
                    "warnings": "; ".join(str(item.message) for item in caught),
                })
    with (output / "spy_ivv_spec_sensitivity.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sensitivity[0]))
        writer.writeheader()
        writer.writerows(sensitivity)

    manifest = {
        "status": "private_exploratory_candidate_scan",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_panel": args.panel,
        "pairs": [f"{left}/{right}" for left, right in PAIRS],
        "windows": WINDOWS,
        "test": "Engle-Granger with constant, AIC-selected lag; adjusted-close total-return log levels",
        "spy_ivv_sensitivity": "SPY/IVV price-only versus total-return levels and constant versus intercept-plus-trend specifications across the same windows; exploratory specification diagnostics, not a second selection family.",
        "multiple_testing": "BH q-values apply to the nine full-available-window pair tests only; subwindows are stability diagnostics and are not an inferential family.",
        "limitations": [
            "Retrospective adjusted histories, not point-in-time or executable data.",
            "Pair list is small and hypothesis-driven; it is not a comprehensive search.",
            "Window checks are descriptive, with samples beginning on different dates where history is unavailable.",
            "No borrow, spread, impact, tax, capital-control, or conversion-feasibility analysis is included.",
            "Results are not evidence of profitable or deployable trading strategies.",
            "Raw and derived market data remain private and are not distributed.",
        ],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"Wrote private candidate scan: {output.relative_to(ROOT)}")
    for row in full_rows:
        print(
            f"{row['left']}/{row['right']}: p={row['eg_pvalue']:.6g}, "
            f"q={row['bh_qvalue_full_pair_family']:.6g}, "
            f"rho={row['return_correlation']:.4f}, n={row['observations']}"
        )


if __name__ == "__main__":
    main()
