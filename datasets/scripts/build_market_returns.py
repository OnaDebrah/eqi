"""Build private split-adjusted price and total-return panels from pilot snapshots.

This derives daily returns without changing provider-native raw snapshots. The
Alpaca IEX price history is split-adjusted using Yahoo corporate-action data;
its experimental total-return series also uses Yahoo dividend actions and is
therefore not an independent provider comparison.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "datasets" / "raw"
PRIVATE = ROOT / "datasets" / "private"
DEFAULT_YAHOO = "market-pilot-20261212T145130Z"
DEFAULT_ALPACA = "market-pilot-20261212T142507Z"
SYMBOLS = ("AAPL", "SPY")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def date_key(timestamp: str) -> str:
    return datetime.fromisoformat(timestamp.replace("Z", "+00:00")).date().isoformat()


def number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def provider_payload(snapshot_id: str, prefix: str, symbol: str) -> dict[str, Any]:
    directory = RAW / snapshot_id
    matches = sorted(directory.glob(f"*_{prefix}_{symbol}.json"))
    if len(matches) != 1:
        raise SystemExit(f"Expected one {prefix} payload for {symbol} in {directory}")
    return load_json(matches[0])["payload"]


def add_returns(values: list[dict[str, Any]], source_key: str, target_key: str) -> None:
    previous: float | None = None
    for row in values:
        current = number(row.get(source_key))
        row[target_key] = current / previous - 1.0 if current is not None and previous else None
        if current is not None:
            previous = current


def build_symbol(symbol: str, yahoo_payload: dict[str, Any], alpaca_payload: dict[str, Any]) -> list[dict[str, Any]]:
    yahoo = {date_key(bar["t"]): bar for bar in yahoo_payload.get("bars", [])}
    alpaca = {date_key(bar["t"]): bar for bar in alpaca_payload.get("bars", [])}
    dates = sorted(yahoo.keys() | alpaca.keys())

    split_events: list[tuple[str, float]] = []
    for day, bar in yahoo.items():
        ratio = number(bar.get("Stock Splits"))
        if ratio is not None and ratio > 0 and ratio != 1:
            split_events.append((day, ratio))

    rows: list[dict[str, Any]] = []
    for day in dates:
        y = yahoo.get(day, {})
        a = alpaca.get(day, {})
        # Back-adjust earlier raw Alpaca prices and volumes to the share basis
        # represented by Yahoo's split-adjusted historical Close series.
        future_split_factor = math.prod(ratio for split_day, ratio in split_events if split_day > day)
        raw_close = number(a.get("c"))
        raw_volume = number(a.get("v"))
        yahoo_close = number(y.get("Close"))
        yahoo_adj_close = number(y.get("Adj Close"))
        dividend = number(y.get("Dividends"))
        rows.append({
            "date": day,
            "symbol": symbol,
            "yahoo_close_split_adjusted": yahoo_close,
            "yahoo_adj_close_total_return_basis": yahoo_adj_close,
            "yahoo_dividend_per_share": dividend,
            "yahoo_split_ratio_on_date": number(y.get("Stock Splits")),
            "yahoo_split_adjusted_price_return": None,
            "yahoo_adj_close_total_return": None,
            "alpaca_iex_raw_close": raw_close,
            "alpaca_close_on_yahoo_split_basis": raw_close / future_split_factor if raw_close is not None else None,
            "alpaca_volume_on_yahoo_split_basis": raw_volume * future_split_factor if raw_volume is not None else None,
            "alpaca_split_adjusted_price_return": None,
            "alpaca_split_adjusted_total_return_using_yahoo_dividends": None,
        })

    # Returns use each provider's own available session sequence. The Alpaca
    # total-return series uses Yahoo dividend actions and is labeled accordingly.
    add_returns(rows, "yahoo_close_split_adjusted", "yahoo_split_adjusted_price_return")
    add_returns(rows, "yahoo_adj_close_total_return_basis", "yahoo_adj_close_total_return")
    add_returns(rows, "alpaca_close_on_yahoo_split_basis", "alpaca_split_adjusted_price_return")

    previous_alpaca_close: float | None = None
    for row in rows:
        current = number(row.get("alpaca_close_on_yahoo_split_basis"))
        dividend = number(row.get("yahoo_dividend_per_share"))
        if current is not None and previous_alpaca_close is not None and dividend is not None:
            row["alpaca_split_adjusted_total_return_using_yahoo_dividends"] = (
                (current + dividend) / previous_alpaca_close - 1.0
            )
        if current is not None:
            previous_alpaca_close = current
    return rows


def return_comparison(rows: list[dict[str, Any]], yahoo_key: str, alpaca_key: str) -> dict[str, Any]:
    matched = [
        (row["date"], number(row.get(yahoo_key)), number(row.get(alpaca_key)))
        for row in rows
        if number(row.get(yahoo_key)) is not None and number(row.get(alpaca_key)) is not None
    ]
    differences = [(day, abs(yahoo_return - alpaca_return) * 10_000) for day, yahoo_return, alpaca_return in matched]
    worst = max(differences, key=lambda pair: pair[1]) if differences else (None, None)
    return {
        "matched_return_dates": len(matched),
        "median_absolute_difference_bp": statistics.median(value for _, value in differences) if differences else None,
        "maximum_absolute_difference_bp": worst[1],
        "maximum_difference_date": worst[0],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yahoo-snapshot", default=DEFAULT_YAHOO)
    parser.add_argument("--alpaca-snapshot", default=DEFAULT_ALPACA)
    parser.add_argument("--symbols", nargs="+", default=None)
    parser.add_argument("--yahoo-only", action="store_true", help="build Yahoo-only returns without Alpaca fields")
    args = parser.parse_args()
    symbols = tuple(args.symbols or SYMBOLS)
    if len(set(symbols)) != len(symbols):
        parser.error("symbols must be unique")
    if args.symbols and not args.yahoo_only:
        parser.error("--symbols is supported only with --yahoo-only")

    suffix = "yahoo-only" if args.yahoo_only else f"vs-{args.alpaca_snapshot}"
    output = PRIVATE / f"market-returns-{args.yahoo_snapshot}-{suffix}"
    output.mkdir(parents=True, exist_ok=True)
    summaries = []
    for symbol in symbols:
        yahoo_payload = provider_payload(args.yahoo_snapshot, "yahoo_finance_yfinance", symbol)
        alpaca_payload = {"bars": []} if args.yahoo_only else provider_payload(args.alpaca_snapshot, "alpaca", symbol)
        rows = build_symbol(symbol, yahoo_payload, alpaca_payload)
        path = output / f"{symbol.lower()}_daily_returns.csv"
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        matched = [row for row in rows if row["yahoo_close_split_adjusted"] is not None and row["alpaca_close_on_yahoo_split_basis"] is not None]
        yahoo_rows = [row for row in rows if row["yahoo_close_split_adjusted"] is not None]
        comparison_start = "2020-09-01"
        post_split = [row for row in rows if row["date"] >= comparison_start]
        summaries.append({
            "symbol": symbol,
            "rows_union": len(rows),
            "matched_sessions": len(matched),
            "matched_start": matched[0]["date"] if matched else None,
            "matched_end": matched[-1]["date"] if matched else None,
            "yahoo_rows": len(yahoo_rows),
            "yahoo_start": yahoo_rows[0]["date"] if yahoo_rows else None,
            "yahoo_end": yahoo_rows[-1]["date"] if yahoo_rows else None,
            "yahoo_split_events": sum(
                number(row["yahoo_split_ratio_on_date"]) not in (None, 0, 1)
                for row in rows
            ),
            "post_2020_08_31_price_return_comparison": return_comparison(
                post_split,
                "yahoo_split_adjusted_price_return",
                "alpaca_split_adjusted_price_return",
            ),
            "post_2020_08_31_total_return_comparison": return_comparison(
                post_split,
                "yahoo_adj_close_total_return",
                "alpaca_split_adjusted_total_return_using_yahoo_dividends",
            ),
            "output_csv": path.name,
        })

    manifest = {
        "status": "private_internal_experiment",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "yahoo_snapshot": args.yahoo_snapshot,
        "alpaca_snapshot": None if args.yahoo_only else args.alpaca_snapshot,
        "symbols": summaries,
        "transformations": {
            "yahoo_price_returns": "pct_change of Yahoo Close; historical Close is split-adjusted by provider",
            "yahoo_total_returns": "pct_change of Yahoo Adj Close; vendor retrospective dividend-adjusted series",
            "alpaca_price_returns": "raw IEX close back-adjusted for splits using Yahoo Stock Splits events, then pct_change",
            "alpaca_total_returns": "split-adjusted IEX close return plus Yahoo Dividends on ex-date; dividend actions are Yahoo-sourced, not independent Alpaca data",
        },
        "limitations": [
            "All adjusted history is retrospective and is not an executable point-in-time price series.",
            "Alpaca IEX bars represent a limited feed and can differ from consolidated-market closes.",
            "The Alpaca total-return series uses Yahoo corporate actions and is not an independent provider comparison.",
            "Raw provider snapshots remain unchanged; derived CSVs are private and not for redistribution.",
        ],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"Created private return panel: {output.relative_to(ROOT)}")
    for summary in summaries:
        if args.yahoo_only:
            print(f"{summary['symbol']}: {summary['yahoo_rows']} Yahoo rows; {summary['yahoo_start']} to {summary['yahoo_end']}")
        else:
            print(f"{summary['symbol']}: {summary['matched_sessions']} matched sessions; {summary['matched_start']} to {summary['matched_end']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
