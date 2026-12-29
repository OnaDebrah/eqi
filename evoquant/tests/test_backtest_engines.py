"""Chapter 45: both engines against a hand-worked example, and the printed code."""
import importlib.util
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT/"research/experiments/ch45"
sys.path.insert(0, str(HERE))
from ledger import Fill, Ledger  # noqa: E402
from vectorized import load, simulate  # noqa: E402

_spec = importlib.util.spec_from_file_location("ch45_run", HERE/"run.py")
ch45 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ch45)

# Not the registered fixture. Worked by hand below.
SMALL = """session,instrument,open,close,volume,target
2030-01-01,ALFA,10.00,10.00,1000,150
2030-01-01,BETA,20.00,20.00,1000,0
2030-01-02,ALFA,11.00,12.00,1009,0
2030-01-02,BETA,20.00,21.00,1000,50
2030-01-03,ALFA,9.00,9.00,5000,
2030-01-03,BETA,22.00,23.00,1000,
"""


def flush_left(text):
    return "\n".join(line.strip() for line in text.strip().splitlines())


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.fixture = Path(cls.folder.name)/"small.csv"
        cls.fixture.write_text(SMALL)
        cls.binary = ch45.build(cls.folder.name)
        _, cls.names, cls.o, cls.c, cls.v, cls.t = load(cls.fixture)

    def both(self, same_close, capped):
        python = simulate(self.o, self.c, self.v, self.t, same_close, capped)
        cpp = ch45.run_cpp(self.binary, self.fixture, same_close, capped)
        self.assertLess(ch45.reconcile(python, cpp), 1e-9)
        self.assertLess(ch45.replay(*python, self.c, self.names), 1e-9)
        return python

    def test_next_open_with_cap(self):
        fills, marks = self.both(False, True)
        # Session 2: 150 wanted, cap 100. Session 3: sell 100, buy 50.
        self.assertEqual([f[:4] for f in fills], [(1, 0, 150, 100), (2, 0, -100, -100), (2, 1, 50, 50)])
        cash = 100_000 - 100*11.02 - 1
        self.assertAlmostEqual(marks[1][4], cash + 100*12)
        cash += 100*8.98 - 1 - 50*22.02 - 1
        self.assertAlmostEqual(marks[2][4], cash + 50*23)

    def test_same_close_without_cap(self):
        fills, marks = self.both(True, False)
        self.assertEqual([f[:4] for f in fills], [(0, 0, 150, 150), (1, 0, -150, -150), (1, 1, 50, 50)])
        cash = 100_000 - 150*10.02 - 1 + 150*11.98 - 1 - 50*21.02 - 1
        self.assertAlmostEqual(marks[2][4], cash + 50*23)

    def test_mixed_cases_agree(self):
        self.both(False, False)
        self.both(True, True)

    def test_comparison_finds_a_fault(self):
        good = simulate(self.o, self.c, self.v, self.t, False, True)
        bad = ([*good[0][:1], (*good[0][1][:5], good[0][1][5] + 0.01, *good[0][1][6:]), *good[0][2:]], good[1])
        with self.assertRaisesRegex(AssertionError, "first divergence at fill 1"):
            ch45.reconcile(good, bad)

    def test_both_refuse_negative_cash(self):
        path = Path(self.folder.name)/"large.csv"
        path.write_text(SMALL.replace("1000,150", "1000,15000"))
        _, _, o, c, v, t = load(path)
        with self.assertRaises(ValueError):
            simulate(o, c, v, t, False, False)
        with self.assertRaises(subprocess.CalledProcessError):
            ch45.run_cpp(self.binary, path, False, False)

    def test_duplicate_fill_is_rejected(self):
        ledger, fill = Ledger(100.0), Fill("a", "o", "ALFA", 1, 1, 10.0, 1.0, 0, 0)
        ledger.apply_fill(fill)
        with self.assertRaises(ValueError):
            ledger.apply_fill(fill)
        self.assertEqual(ledger.cash, 89.0)


if __name__ == "__main__":
    unittest.main()
