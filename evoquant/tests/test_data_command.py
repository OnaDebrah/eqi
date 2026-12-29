"""The data command and the freeze records. Made-up prices; no network."""
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from evoquant.data import AlpacaMarketDataClient, ProviderError, YahooFinanceClient
from evoquant.data import providers

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("get_data", ROOT / "datasets/scripts/get_data.py")
get_data = importlib.util.module_from_spec(spec); spec.loader.exec_module(get_data)
DAYS = ["2026-12-09", "2026-12-10", "2026-12-11", "2026-12-14"]


class Empty:
    empty = True


class CommandTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(); self.addCleanup(folder.cleanup); self.dir = Path(folder.name)
        self.source = self.dir / "mine"; self.source.mkdir()
        for name, value in (("ROOT", self.dir), ("RAW", self.dir / "raw"), ("PRIVATE", self.dir / "private"),
                            ("PRICE_SETS", {"small": ("snap", "AAA BBB", "0")})):
            patch = mock.patch.object(get_data, name, value); patch.start(); self.addCleanup(patch.stop)
        get_data.prices.__defaults__[0].clear()

    def write(self, symbol, close=10.0, header=("Date", *get_data.FIELDS)):
        with (self.source / f"{symbol}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle); writer.writerow(header)
            writer.writerows([d, 10, 11, 9, close, 8, 100] for d in DAYS)

    def run_command(self, *words):
        out = io.StringIO(); code = None
        with mock.patch.object(sys, "argv", ["get_data.py", *words]), mock.patch.object(get_data.subprocess, "run"), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                get_data.main()
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue()

    def small(self, *more):
        return self.run_command("small", "--provider", "csv", "--from", str(self.source), *more)

    def first_close(self):
        get_data.prices.__defaults__[0].clear()
        record = json.loads((self.dir / "raw/snap/01_yahoo_finance_yfinance_AAA.json").read_text())
        return record["payload"]["bars"][0]["Close"]

    def test_a_set_is_saved_in_the_layout_the_experiments_read(self):
        self.write("AAA"); self.write("BBB")
        self.assertIsNone(self.small()[0])
        record = json.loads((self.dir / "raw/snap/02_yahoo_finance_yfinance_BBB.json").read_text())
        self.assertEqual(record["provider"], "reader_csv")
        self.assertEqual([b["t"][:10] for b in record["payload"]["bars"]], DAYS[:3])      # stops at the book's last day
        self.assertEqual(record["payload"]["bars"][0]["Adj Close"], 8.0)

    def test_the_log_file_records_failures_and_successes(self):
        self.write("AAA"); record = self.dir / "downloads.log"
        self.assertEqual(self.small("--log", str(record))[0], "Failed: small")
        self.write("BBB"); get_data.prices.__defaults__[0].clear()
        self.assertIsNone(self.small("--log", str(record))[0])
        text = record.read_text()
        self.assertIn("ERROR   evoquant.get_data: set small failed", text)
        self.assertIn("INFO    evoquant.get_data: set small saved", text)
        self.assertEqual(self.small("--log", str(self.dir / "no/such/folder.log"))[0], 2)

    def test_nothing_is_saved_when_one_ticker_fails(self):
        self.write("AAA")
        code, text = self.small()
        self.assertIn("small", code); self.assertIn("BBB.csv does not exist", text)
        self.assertEqual(list((self.dir / "raw").iterdir()), [])

    def test_an_existing_set_is_kept_unless_forced(self):
        self.write("AAA"); self.write("BBB"); self.small(); self.first_close()
        self.write("AAA", close=20.0)
        code, text = self.small()
        self.assertIsNone(code); self.assertIn("already here", text)
        self.assertEqual(self.first_close(), 10.0)
        self.assertIsNone(self.small("--force")[0])
        self.assertEqual(self.first_close(), 20.0)

    def test_bad_prices_and_missing_columns_are_named(self):
        self.write("AAA", close=0); self.write("BBB", header=("Date", "Open", "High", "Low", "Close", "Other", "Volume"))
        text = self.small()[1]
        self.assertIn("AAA has 3 days without a positive Close", text); self.assertIn("no column named Adj Close", text)

    def test_own_tickers_and_mistakes(self):
        self.write("AAA")
        self.assertIsNone(self.run_command("prices", "AAA", "--provider", "csv", "--from", str(self.source))[0])
        self.assertTrue((self.dir / "private/prices/AAA.csv").is_file())
        self.assertIn("unknown set nope", self.run_command("nope")[1])
        self.assertIn("YYYY-MM-DD", self.run_command("small", "--end", "11/12/2026")[1])


class ProviderTests(unittest.TestCase):
    def test_yahoo_unknown_ticker_is_an_error(self):
        fake = mock.Mock(); fake.Ticker.return_value.history.return_value = Empty()
        with mock.patch.dict(sys.modules, {"yfinance": fake}), self.assertRaisesRegex(ProviderError, "check the ticker"):
            YahooFinanceClient().stock_history("NOPE")

    def test_alpaca_prices_and_unknown_ticker(self):
        client = AlpacaMarketDataClient("test", "test")
        with mock.patch.object(providers, "_read_json", return_value={"bars": None, "next_page_token": None}), \
                self.assertRaisesRegex(ProviderError, "check the ticker"):
            client.stock_bars("NOPE", "1Day", "2020-01-01", "2020-02-01")

        def reply(url, headers, timeout):
            price = 9.0 if "adjustment=all" in url else 10.0
            return {"bars": [{"t": "2026-12-10T05:00:00Z", "o": price, "h": price, "l": price, "c": price, "v": 5}], "next_page_token": None}
        with mock.patch.dict(os.environ, {"ALPACA_API_KEY_ID": "test", "ALPACA_API_SECRET_KEY": "test"}), \
                mock.patch.object(providers, "_read_json", side_effect=reply):
            row, = get_data.from_alpaca("AAA", "2026-01-01", "2026-12-11", None)
        self.assertEqual((row["t"][:10], row["Close"], row["Adj Close"]), ("2026-12-10", 10.0, 9.0))


class FreezeTests(unittest.TestCase):
    def test_frozen_files_are_unchanged(self):
        for name in ("vol1_market", "vol2_market", "vol3_market", "ch45"):
            folder = ROOT / "research/experiments" / name
            record = json.loads((folder / "freeze.json").read_text())
            for path, digest in (record.get("sha256") or record).items():
                file = ROOT / path if (ROOT / path).is_file() else folder / path
                self.assertEqual(hashlib.sha256(file.read_bytes()).hexdigest(), digest, path)


if __name__ == "__main__":
    unittest.main()
