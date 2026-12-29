"""Download the market data used by the book's experiments, or prices for any ticker.

    python datasets/scripts/get_data.py list                 what each set holds and needs
    python datasets/scripts/get_data.py etfs pairs           download some sets
    python datasets/scripts/get_data.py all                  every set that needs no key
    python datasets/scripts/get_data.py prices MSFT NVDA     your own tickers, one CSV each

Prices come from Yahoo Finance unless you choose another source:

    --provider alpaca              Alpaca (keys in .env; history starts in 2016)
    --log FILE                     add a dated record of the downloads to FILE
    --provider csv --from FOLDER   your own files, FOLDER/SYMBOL.csv, with the columns
                                   Date, Open, High, Low, Close, Adj Close, Volume

Price sets stop at 2026-12-11, the last day used in the book. Files go to datasets/raw/
and datasets/private/, which Git ignores. You download the data under the provider's terms;
check them before you share it or use it commercially.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW, PRIVATE, EXPERIMENTS = ROOT / "datasets/raw", ROOT / "datasets/private", ROOT / "research/experiments"
sys.path.insert(0, str(ROOT / "evoquant/python"))
from evoquant.data.providers import (AlpacaMarketDataClient, FREDClient, ProviderError,  # noqa: E402
                                     YahooFinanceClient)
from evoquant.logs import disable_logging, enable_logging  # noqa: E402

log = logging.getLogger("evoquant.get_data")

BOOK_END = "2026-12-11"
FIELDS = ("Open", "High", "Low", "Close", "Adj Close", "Volume")
# The folder names are the ones written in the experiment scripts and in the book.
PRICE_SETS = {
    "etfs": ("market-pilot-20261212T152702Z", "SPY QQQ IWM EFA EEM TLT IEF LQD GLD VNQ DBC",
             "26, 31, 32, 34-38, 46-50, 52-54, 60, 63, 64, 66, 68, 69"),
    "sectors": ("market-pilot-20261212T152214Z", "XLB XLE XLF XLI XLK XLP XLU XLV XLY", "26, 28, 33"),
    "pairs": ("market-pilot-20261212T162009Z",
              "SPY IVV VOO GOOG GOOGL XOM CVX WMT TGT JPM BAC EWA EWC EEM VWO", "28, 51, 55-59, 61"),
    "styles": ("market-pilot-20261212T174050Z", "SPY VTV VUG IWM QUAL USMV", "29"),
    "apple": ("market-pilot-20261212T144617Z", "AAPL SPY", "61"),
}
OTHER_SETS = {
    "hourly": ("39", "Yahoo", "SPY, EFA and DBC hourly bars, last two years"),
    "french": ("25-27, 29, 31-33, 35, 36 and later (volume tests)", "Kenneth French Data Library", "factor and portfolio returns"),
    "capm": ("15", "Kenneth French Data Library", "US, Europe and Japan portfolios"),
    "ecb": ("11", "European Central Bank", "USD and GBP per EUR, 2022-2023"),
    "fx": ("30", "FRED, key needed", "EUR/USD and three-month interest rates"),
    "gdp": ("43", "FRED, key needed", "first-release and latest US GDP growth"),
    "quotes": ("40", "Alpaca, keys needed", "one session of SIP quotes"),
    "trades": ("41", "Alpaca, keys needed; get quotes first", "one session of SIP trades"),
    "news": ("61", "Alpaca, keys needed", "AAPL and GOOG news timestamps"),
}
NO_KEY = [*PRICE_SETS, "hourly", "french", "capm", "ecb"]
SCRIPTS = {"hourly": "ch39/run_market_illustration.py", "gdp": "ch43/run_alfred_pit.py",
           "quotes": "ch40/run_market_illustration.py", "trades": "ch41/run_market_illustration.py",
           "news": "ch61/fetch_alpaca_news.py"}
ECB_URL = ("https://data-api.ecb.europa.eu/service/data/EXR/D.USD+GBP.EUR.SP00.A"
           "?startPeriod=2022-01-01&endPeriod=2023-12-31&format=csvdata")


def load_env() -> None:
    """Read KEY=VALUE lines from .env; real environment variables win."""
    path = ROOT / ".env"
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip().removeprefix("export ").lstrip()
        if line and not line.startswith("#") and "=" in line:
            name, value = line.split("=", 1)
            value = value.strip().strip("'\"")
            if value:
                os.environ.setdefault(name.strip(), value)


def number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def from_yahoo(symbol: str, start: str, end: str, _folder) -> list[dict]:
    # Yahoo's Close is adjusted for splits; Adj Close is also adjusted for dividends.
    frame = YahooFinanceClient().stock_history(symbol, period="max").payload["bars"]
    names = ["t", *map(str, frame.columns)]
    columns = [[t.isoformat() for t in frame.index], *([number(v) for v in frame[c]] for c in frame.columns)]
    return [dict(zip(names, row)) for row in zip(*columns)]


def from_alpaca(symbol: str, start: str, end: str, _folder) -> list[dict]:
    client = AlpacaMarketDataClient()
    until = (date.fromisoformat(end) + timedelta(days=1)).isoformat()
    get = lambda how: client.stock_bars(symbol, "1Day", max(start, "2016-01-01"), until,
                                        feed="sip", adjustment=how).payload["bars"]
    total = {b["t"][:10]: b["c"] for b in get("all")}
    return [{"t": b["t"][:10] + "T00:00:00-05:00", "Open": number(b["o"]), "High": number(b["h"]),
             "Low": number(b["l"]), "Close": number(b["c"]), "Adj Close": number(total.get(b["t"][:10])),
             "Volume": number(b["v"])} for b in get("split")]


def from_csv(symbol: str, start: str, end: str, folder) -> list[dict]:
    path = Path(folder) / f"{symbol}.csv"
    if not path.is_file():
        raise ProviderError(f"{path} does not exist")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in ("Date", *FIELDS) if c not in (reader.fieldnames or [])]
        if missing:
            raise ProviderError(f"{path} has no column named {', '.join(missing)}")
        rows = [{"t": date.fromisoformat(r["Date"][:10]).isoformat() + "T00:00:00-05:00",
                 **{c: number(r[c]) for c in FIELDS}} for r in reader]
    return sorted(rows, key=lambda r: r["t"])


PROVIDERS = {"yahoo": ("yahoo_finance_yfinance", from_yahoo), "alpaca": ("alpaca", from_alpaca), "csv": ("reader_csv", from_csv)}


def prices(symbol: str, args, cache={}) -> list[dict]:
    if symbol not in cache:
        rows = PROVIDERS[args.provider][1](symbol, args.start, args.end, args.source)
        cache[symbol] = [r for r in rows if args.start <= r["t"][:10] <= args.end]
    rows = cache[symbol]
    if not rows:
        raise ProviderError(f"no prices for {symbol} between {args.start} and {args.end}; check the ticker and the dates")
    days = [r["t"][:10] for r in rows]
    if len(set(days)) != len(days):
        raise ProviderError(f"{symbol} has two rows for the same day")
    bad = sum(not (r.get("Close") and r["Close"] > 0 and r.get("Adj Close") and r["Adj Close"] > 0) for r in rows)
    if bad:
        raise ProviderError(f"{symbol} has {bad} days without a positive Close and Adj Close")
    return rows


def describe(symbol: str, rows: list[dict], end: str) -> str:
    last = rows[-1]["t"][:10]
    late = date.fromisoformat(min(end, date.today().isoformat())) - date.fromisoformat(last) > timedelta(days=7)
    if late:
        log.warning("%s ends early, on %s", symbol, last)
    return f"  {symbol:<6} {len(rows):>6} days  {rows[0]['t'][:10]} to {last}" + ("  WARNING: ends early" if late else "")


class AlreadyHere(Exception):
    """The set was downloaded before."""


def new_folder(path: Path, force: bool) -> Path:
    """A temporary sibling; `keep` moves it into place only when every file has arrived."""
    if path.exists() and not force:
        raise AlreadyHere(f"{path.relative_to(ROOT)} is already here; add --force to download it again")
    part = path.with_name(path.name + ".part")
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    return part


def keep(part: Path, path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    part.rename(path)


sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
now = lambda: datetime.now(timezone.utc).isoformat()


def get_price_set(name: str, args) -> None:
    folder, symbols, _ = PRICE_SETS[name]
    symbols = symbols.split(); out = RAW / folder; found = {}; failed = []
    part = new_folder(out, args.force)
    try:
        with ThreadPoolExecutor(4) as pool:      # a few at a time, which is kind to the provider
            waiting = {symbol: pool.submit(prices, symbol, args) for symbol in symbols}
        for symbol in symbols:
            try:
                found[symbol] = waiting[symbol].result()
                print(describe(symbol, found[symbol], args.end))
            except ProviderError as error:
                failed.append(f"{symbol}: {error}")
        if failed:
            raise ProviderError("nothing was saved because these failed:\n  " + "\n  ".join(failed))
        files = {}
        for i, (symbol, rows) in enumerate(found.items(), 1):
            # The experiments look for this file name whichever provider was used; the true one is inside.
            path = part / f"{i:02d}_yahoo_finance_yfinance_{symbol}.json"
            path.write_text(json.dumps({"provider": PROVIDERS[args.provider][0], "symbol": symbol, "fetched_at": now(),
                                        "request_parameters": {"start": args.start, "end": args.end},
                                        "payload": {"symbol": symbol, "bars": rows}}) + "\n")
            files[path.name] = sha(path)
        (part / "manifest.json").write_text(json.dumps({"snapshot_id": folder, "provider": PROVIDERS[args.provider][0],
            "retrieved_at_utc": now(), "end": args.end, "sha256": files}, indent=2) + "\n")
        keep(part, out)
    finally:
        shutil.rmtree(part, ignore_errors=True)
    subprocess.run([sys.executable, str(ROOT / "datasets/scripts/build_market_returns.py"), "--yahoo-only",
                    "--yahoo-snapshot", folder, "--symbols", *symbols], check=True, stdout=subprocess.DEVNULL)


def get_own(symbols: list[str], args) -> None:
    out = PRIVATE / "prices"; out.mkdir(parents=True, exist_ok=True); failed = []
    for symbol in symbols:
        if Path(symbol).name != symbol:
            raise SystemExit(f"{symbol} is not a ticker")
        try:
            rows = prices(symbol, args)
        except ProviderError as error:
            log.error("%s failed: %s", symbol, error); failed.append(str(error)); continue
        with (out / f"{symbol}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle); writer.writerow(["Date", *FIELDS])
            writer.writerows([r["t"][:10], *(r.get(c) for c in FIELDS)] for r in rows)
        log.info("%s saved: %d days", symbol, len(rows))
        print(describe(symbol, rows, args.end) + f"  -> {(out / symbol).relative_to(ROOT)}.csv")
    if failed:
        raise SystemExit("Not saved:\n  " + "\n  ".join(failed))


def download(url: str) -> bytes:
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            return response.read(20_000_000)
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise ProviderError(f"{url.split('?')[0]} could not be downloaded: {error}") from None


def get_zips(folder: str, urls: dict[str, str], args) -> Path:
    out = RAW / folder; part = new_folder(out, args.force)
    try:
        for name, url in urls.items():
            data = download(url)
            if data[:2] != b"PK":
                raise ProviderError(f"{name} is not a zip file")
            (part / name).write_bytes(data)
        (part / "manifest.json").write_text(json.dumps({"retrieved_at_utc": now(), "sha256": {n: sha(part / n) for n in urls}}, indent=2) + "\n")
        keep(part, out)
    finally:
        shutil.rmtree(part, ignore_errors=True)
    print(f"  {len(urls)} files -> {out.relative_to(ROOT)}")
    return out


def get_other(name: str, args) -> None:
    if name == "french":
        import importlib.util
        spec = importlib.util.spec_from_file_location("vol1_analysis", EXPERIMENTS / "vol1_market/analysis.py")
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        base = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
        get_zips("french-latest", {n: base + n for n in module.FILES.values()}, args)
    elif name == "capm":
        record = json.loads((EXPERIMENTS / "ch15/manifest.json").read_text())
        get_zips("french-capm", {n: v["url"] for n, v in record.items()}, args)
    elif name == "ecb":
        part = new_folder(RAW / "ecb-fx", args.force)
        try:
            (part / "ecb.csv").write_bytes(download(ECB_URL))
            subprocess.run([sys.executable, str(EXPERIMENTS / "ch11/prepare.py"), str(part / "ecb.csv")], check=True)
            keep(part, RAW / "ecb-fx")
        finally:
            shutil.rmtree(part, ignore_errors=True)
        print("  research/experiments/ch11/ecb_fx.csv")
    elif name == "fx":
        client = FREDClient(); folder = "chapter30-fx-rates-20261212T180425Z"
        part = new_folder(RAW / folder, args.force)
        try:
            for series in ("DEXUSEU", "IR3TIB01EZM156N", "IR3TIB01USM156N"):
                result = client.series_observations(series, "1999-01-01", BOOK_END)
                (part / f"{series}.json").write_text(json.dumps({"provider": result.provider, "series_id": series,
                    "fetched_at": result.fetched_at.isoformat(), "payload": result.payload}) + "\n")
                print(f"  {series}: {len(result.payload['observations'])} observations")
            (part / "manifest.json").write_text(json.dumps({"snapshot_id": folder, "retrieved_at_utc": now()}) + "\n")
            keep(part, RAW / folder)
        finally:
            shutil.rmtree(part, ignore_errors=True)
    else:   # these experiments hold their own download code and rerun themselves on what they fetch
        env = {**os.environ, "PYTHONPATH": str(ROOT / "evoquant/python")}
        command = [sys.executable, str(EXPERIMENTS / SCRIPTS[name])] + ([] if name == "news" else ["--fetch"])
        if subprocess.run(command, env=env, cwd=ROOT).returncode:
            raise ProviderError("the download stopped; see the message above")


def show() -> None:
    print("Price sets (Yahoo, Alpaca or your own CSV files)")
    for name, (_, symbols, chapters) in PRICE_SETS.items():
        print(f"  {name:<8} Chapters {chapters}\n{'':11}{symbols}")
    print("Other sets")
    for name, (chapters, source, what) in OTHER_SETS.items():
        print(f"  {name:<8} Chapters {chapters}\n{'':11}{what} ({source})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", nargs="+", help="list, all, set names, or: prices TICKER [TICKER ...]")
    parser.add_argument("--provider", choices=PROVIDERS, default="yahoo")
    parser.add_argument("--from", dest="source", help="folder with your CSV files, for --provider csv")
    parser.add_argument("--start", default="1900-01-01", help="first day, YYYY-MM-DD")
    parser.add_argument("--end", help=f"last day; {BOOK_END} for the book's sets, today for your own tickers")
    parser.add_argument("--force", action="store_true", help="replace a set you already have")
    parser.add_argument("--log", metavar="FILE", help="add a dated record of the downloads to FILE")
    args = parser.parse_args()
    own = args.what[0] == "prices"
    args.end = args.end or (date.today().isoformat() if own else BOOK_END)
    try:
        if date.fromisoformat(args.start) > date.fromisoformat(args.end):
            parser.error("--start is after --end")
    except ValueError:
        parser.error("dates must be written YYYY-MM-DD")
    if (args.provider == "csv") != (args.source is not None):
        parser.error("--provider csv and --from FOLDER go together")
    load_env()
    if args.what == ["list"]:
        return show()
    if own and len(args.what) == 1:
        parser.error("name at least one ticker, for example: prices MSFT")
    if not args.log:
        return get_all(parser, args, own)
    try:
        enable_logging("INFO", args.log)
    except OSError as error:
        parser.error(f"cannot write the log file: {error}")
    try:
        get_all(parser, args, own)
    except Exception:
        log.exception("stopped by an unexpected error")
        raise
    finally:
        disable_logging()


def get_all(parser, args, own: bool) -> None:
    if own:
        return get_own(args.what[1:], args)
    names = NO_KEY if args.what == ["all"] else args.what
    unknown = [n for n in names if n not in PRICE_SETS and n not in OTHER_SETS]
    if unknown:
        parser.error(f"unknown set {', '.join(unknown)}; run with `list` to see the names, or use: prices {unknown[0]}")
    failed = []
    for name in names:
        print(name)
        try:
            get_price_set(name, args) if name in PRICE_SETS else get_other(name, args)
            log.info("set %s saved", name)
        except AlreadyHere as note:
            log.info("set %s skipped: %s", name, note)
            print(f"  {note}")
        except (ProviderError, subprocess.CalledProcessError) as error:
            log.error("set %s failed: %s", name, error)
            print(f"  FAILED: {error}"); failed.append(name)
    if failed:
        raise SystemExit("Failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
