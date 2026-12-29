"""Freeze, run and reconcile C45-ENGINE-01.

python run.py freeze   record the hashes of the design, fixture and code (refuses to overwrite)
python run.py          check the hashes, run every case in both engines, write the results
"""
import csv
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ledger import Fill, Ledger  # noqa: E402
from vectorized import load, simulate  # noqa: E402

FROZEN = ["protocol.md", "fixture.csv", "vectorized.py", "engine.cpp", "account.hpp", "ledger.py", "run.py"]
FLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off"]
TOLERANCE = 1e-6
CASES = {"baseline": (False, True), "comparator": (True, False),
         "open_uncapped": (False, False), "close_capped": (True, True)}


def digest(name):
    return hashlib.sha256((HERE/name).read_bytes()).hexdigest()


def build(folder):
    binary = Path(folder)/"engine"
    subprocess.run(["c++", *FLAGS, str(HERE/"engine.cpp"), "-o", str(binary)], check=True)
    return binary


def run_cpp(binary, fixture, same_close, capped):
    text = subprocess.run([str(binary), str(fixture), "close" if same_close else "open",
                           "capped" if capped else "uncapped"],
                          check=True, capture_output=True, text=True).stdout
    fills, marks = [], []
    for row in csv.reader(text.splitlines()):
        if row[0] == "F":
            fills.append((*map(int, row[1:5]), float(row[5]), float(row[6]), *map(int, row[7:])))
        else:
            marks.append((int(row[1]), float(row[2]), int(row[3]), int(row[4]), float(row[5])))
    return fills, marks


def reconcile(left, right):
    """Largest money difference; raises at the first event that does not match."""
    worst = 0.0
    for label, a, b in zip(("fill", "mark"), left, right):
        if len(a) != len(b):
            raise AssertionError(f"{label} count {len(a)} != {len(b)}")
        for k, (x, y) in enumerate(zip(a, b)):
            for u, v in zip(x, y):
                exact = isinstance(u, int) and isinstance(v, int)
                if (u != v) if exact else abs(u - v) > TOLERANCE:
                    raise AssertionError(f"first divergence at {label} {k}: {x} != {y}")
                worst = max(worst, abs(u - v))
    return worst


def replay(fills, marks, closes, names):
    """Send the fills through the printed ledger; return its largest equity difference."""
    ledger, worst, k = Ledger(100_000.0), 0.0, 0
    for t, _, _, _, equity in marks:
        while k < len(fills) and fills[k][0] == t:
            _, i, _, quantity, price, *_ = fills[k]
            ledger.apply_fill(Fill(f"f{k}", f"o{k}", names[i], 1 if quantity > 0 else -1,
                                   abs(quantity), price, 1.0, t, k))
            k += 1
        worst = max(worst, abs(ledger.equity(dict(zip(names, closes[t]))) - equity))
    return worst


def money(x):
    return f"{x:,.2f}".replace(",", "{,}")


def signed(x):
    return f"${x:+,.2f}$".replace(",", "{,}")


def tables(sessions, names, volume, out):
    rows = []
    for t, i, wanted, traded, price, cash, *_ in out["baseline"][0]:
        rows.append(f"{sessions[t]} & {names[i]} & ${wanted:+d}$ & {volume[t][i] // 10} & ${traded:+d}$ & "
                    f"{abs(wanted) - abs(traded)} & {price:.2f} & {money(cash)}\\\\")
    (HERE/"orders.tex").write_text(
        "\\begin{tabular}{llrrrrrr}\\toprule\nSession & Asset & Requested & Cap & Filled & Cancelled & Price & Cash after\\\\\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")
    rows = []
    for a, b in zip(out["baseline"][1], out["comparator"][1]):
        rows.append(f"{sessions[a[0]]} & {a[2]} & {a[3]} & {money(a[4])} & {b[2]} & {b[3]} & {money(b[4])} & {signed(b[4] - a[4])}\\\\")
    (HERE/"paths.tex").write_text(
        "\\begin{tabular}{lrrrrrrr}\\toprule\n & \\multicolumn{3}{c}{Next open, capped} & \\multicolumn{3}{c}{Same close, uncapped} & \\\\\n"
        "Session & ALFA & BETA & Equity & ALFA & BETA & Equity & Difference\\\\\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")
    end = {c: out[c][1][-1][4] for c in CASES}
    (HERE/"factorial.tex").write_text(
        "\\begin{tabular}{lrr}\\toprule\nEnding equity (USD) & Capped at 10\\% & No cap\\\\\\midrule\n"
        f"Next open & {money(end['baseline'])} & {money(end['open_uncapped'])}\\\\\n"
        f"Same close & {money(end['close_capped'])} & {money(end['comparator'])}\\\\\n\\bottomrule\\end{{tabular}}\n")


def main():
    if sys.argv[1:] == ["freeze"]:
        with open(HERE/"freeze.json", "x") as f:
            json.dump({name: digest(name) for name in FROZEN}, f, indent=1)
        return
    frozen = json.loads((HERE/"freeze.json").read_text())
    changed = [name for name in FROZEN if frozen[name] != digest(name)]
    if changed:
        raise SystemExit(f"changed since the freeze: {changed}")
    sessions, names, opens, closes, volume, target = load(HERE/"fixture.csv")
    out, report = {}, {}
    with tempfile.TemporaryDirectory() as folder:
        binary = build(folder)
        for case, (same_close, capped) in CASES.items():
            python = simulate(opens, closes, volume, target, same_close, capped)
            cpp = run_cpp(binary, HERE/"fixture.csv", same_close, capped)
            out[case] = python
            report[case] = {
                "status": "registered" if case in ("baseline", "comparator") else "exploratory",
                "fills": len(python[0]), "partial_fills": sum(abs(f[2]) != abs(f[3]) for f in python[0]),
                "cancelled_shares": sum(abs(f[2]) - abs(f[3]) for f in python[0]),
                "traded_shares": sum(abs(f[3]) for f in python[0]),
                "traded_value_usd": round(sum(abs(f[3]) * f[4] for f in python[0]), 2),
                "fees_usd": float(len(python[0])),
                "half_spread_cost_usd": round(sum(abs(f[3]) for f in python[0]) * 0.02, 2),
                "ending_cash_usd": round(python[1][-1][1], 2),
                "ending_equity_usd": round(python[1][-1][4], 2),
                "max_python_cpp_difference_usd": reconcile(python, cpp),
                "max_printed_ledger_difference_usd": replay(*python, closes, names)}
            with open(HERE/f"events_{case}.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["event", "session", "instrument", "requested", "filled", "price", "cash", "ALFA", "BETA", "equity"])
                for t in range(len(sessions)):
                    w.writerows(["fill", sessions[t], names[x[1]], *x[2:4], f"{x[4]:.2f}", f"{x[5]:.2f}", *x[6:], ""]
                                for x in python[0] if x[0] == t)
                    m = python[1][t]
                    w.writerow(["mark", sessions[t], "", "", "", "", f"{m[1]:.2f}", m[2], m[3], f"{m[4]:.2f}"])
    end = {c: out[c][1][-1][4] for c in CASES}
    gap = end["comparator"] - end["baseline"]
    result = {"experiment_id": "C45-ENGINE-01", "cases": report,
              "comparator_minus_baseline_usd": round(gap, 2),
              "comparator_minus_baseline_fraction": gap/100_000,
              "H1_reconciled": True, "H2_paths_differ": out["baseline"] != out["comparator"],
              "environment": {"python": platform.python_version(), "machine": platform.machine(), "flags": FLAGS,
                              "compiler": subprocess.run(["c++", "--version"], capture_output=True, text=True).stdout.splitlines()[0]},
              "freeze": frozen}
    (HERE/"results.json").write_text(json.dumps(result, indent=1) + "\n")
    tables(sessions, names, volume, out)
    print(json.dumps({k: result[k] for k in ("cases", "comparator_minus_baseline_usd", "comparator_minus_baseline_fraction")}, indent=1))


if __name__ == "__main__":
    main()
