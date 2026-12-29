"""Volume I market tests. Rules are fixed in protocol.md."""
from __future__ import annotations
import csv, io, math, zipfile
from pathlib import Path
import numpy as np
from evoquant.strategies.momentum import portfolio, quantile_weights, ts_scores, xs_scores

END, SEED, DRAWS, BLOCK, LAGS = 202610, 20261228, 5000, 12, 6
FILES = {
    "industry": "49_Industry_Portfolios_CSV.zip",
    "factors": "F-F_Research_Data_5_Factors_2x3_CSV.zip",
    "momentum": "F-F_Momentum_Factor_CSV.zip",
    "reversal": "F-F_ST_Reversal_Factor_CSV.zip",
    "value": "Portfolios_Formed_on_BE-ME_CSV.zip",
    "profit": "Portfolios_Formed_on_OP_CSV.zip",
    "variance": "Portfolios_Formed_on_VAR_CSV.zip",
    "dev_factors": "Developed_ex_US_5_Factors_CSV.zip",
    "dev_momentum": "Developed_ex_US_Mom_Factor_CSV.zip",
}
PORTFOLIOS = {"industry", "value", "profit", "variance"}


def parse(text, need_vw=False):
    """First monthly table: (months, {column: decimal returns}); missing is NaN."""
    lines, header, title, rows = text.splitlines(), None, "", []
    for i, line in enumerate(lines):
        cells = [c.strip() for c in next(csv.reader([line]), [])]
        monthly = bool(cells) and len(cells) > 1 and cells[0].isdigit() and len(cells[0]) == 6
        if monthly:
            if header is None:
                j = i - 1
                while j >= 0 and not lines[j].strip():
                    j -= 1
                header = [c.strip() for c in next(csv.reader([lines[j]]))][1:]
                title = " ".join(lines[max(0, j - 3):j])
            rows.append(cells)
        elif rows:
            break
    if not rows:
        raise ValueError("no monthly table")
    if need_vw and "value weight" not in title.lower():
        raise ValueError(f"first table is not value weighted: {title!r}")
    if len(set(header)) != len(header) or any(len(r) != len(header) + 1 for r in rows):
        raise ValueError("malformed table")
    dates = np.array([int(r[0]) for r in rows])
    serial = dates // 100 * 12 + dates % 100
    if np.any(np.diff(serial) != 1):
        raise ValueError("months are not consecutive")
    x = np.array([[float(c) for c in r[1:]] for r in rows])
    x[x <= -99.98] = np.nan
    return dates, {h: x[:, k] / 100 for k, h in enumerate(header)}


def load(folder):
    out = {}
    for key, name in FILES.items():
        with zipfile.ZipFile(Path(folder) / name) as z:
            members = [m for m in z.namelist() if m.lower().endswith(".csv")]
            if len(members) != 1:
                raise ValueError(f"{name}: expected one CSV")
            out[key] = parse(z.read(members[0]).decode("latin-1"), key in PORTFOLIOS)
    return out


def align(*series):
    """Restrict (dates, array) pairs to common finite months through END."""
    common = None
    for d, x in series:
        good = set(d[np.isfinite(x) & (d <= END)].tolist())
        common = good if common is None else common & good
    dates = np.array(sorted(common))
    if np.any(np.diff(dates // 100 * 12 + dates % 100) != 1):
        raise ValueError("gap in common months")
    return dates, [x[np.searchsorted(d, dates)] for d, x in series]


def nw_mean(x):
    x = np.asarray(x, float); n = x.size; u = x - x.mean()
    v = u @ u / n + 2 * sum((1 - k / (LAGS + 1)) * (u[k:] @ u[:-k]) / n for k in range(1, LAGS + 1))
    t = x.mean() / math.sqrt(v / n)
    return float(t), 0.5 * math.erfc(t / math.sqrt(2))


def sharpe(x, axis=-1):
    return np.mean(x, axis=axis) / np.std(x, axis=axis, ddof=1) * math.sqrt(12)


def sharpe_test(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = float(sharpe(a) - sharpe(b)); n = a.size; rng = np.random.default_rng(SEED)
    starts = rng.integers(0, n, (DRAWS, math.ceil(n / BLOCK)))
    idx = ((starts[:, :, None] + np.arange(BLOCK)) % n).reshape(DRAWS, -1)[:, :n]
    boot = sharpe(a[idx]) - sharpe(b[idx])
    return d, float((1 + np.sum(boot - d >= d)) / (DRAWS + 1))


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); out = np.empty(p.size); top = 0.0
    for rank, i in enumerate(order):
        top = max(top, min(1.0, (p.size - rank) * p[i])); out[i] = top
    return out


def stats(excess):
    wealth = np.concatenate([[1.0], np.cumprod(1 + excess)])
    return {"mean": float(excess.mean() * 12), "vol": float(excess.std(ddof=1) * math.sqrt(12)),
            "sharpe": float(sharpe(excess)),
            "max_drawdown": float((wealth / np.maximum.accumulate(wealth) - 1).min())}


def tests(data):
    """Each test: dates, gross excess return, dollars traded, optional benchmark pair."""
    fd, f = data["factors"]; rf, mkt = f["RF"], f["Mkt-RF"]
    out = {}
    # Industries: use the common history in which all 49 series and bills exist.
    idates, ind = data["industry"]
    names = list(ind)
    if len(names) != 49:
        raise ValueError("49 industries required")
    dates, cols = align(*[(idates, ind[k]) for k in names], (fd, rf))
    R, bill = np.array(cols[:-1]), cols[-1]

    def run(w, first, cash):
        """Weights known at first-1 earn from first; entry trades are charged."""
        i = first - 1
        r = portfolio(w[:, i:], R[:, i:])
        rest = 1 - w[:, i:-1].sum(axis=0) if cash else np.zeros(R.shape[1] - i - 1)
        excess = r["gross"] + rest * bill[i + 1:] - (bill[i + 1:] if cash else 0)
        return excess, r["turnover"]

    mom = quantile_weights(xs_scores(R, 12, 1), 5)
    trend = np.maximum(np.nan_to_num(ts_scores(R, 12)), 0) / 49
    equal = np.full_like(R, 1 / 49)
    out["C26-MKT-01"] = dict(dates=dates, start=200001, warm=14,
                             run=lambda i: (*run(mom, i, False), None, None))
    out["C25-MKT-01"] = dict(dates=dates, start=201301, warm=13,
                             run=lambda i: (*run(trend, i, True), *run(equal, i, True)))

    def fixed(d, gross, per, yearly, bench=None):
        traded = np.where(d % 100 == 7, per, 0.0) if yearly else np.full(d.size, per)
        def go(i):
            t = traded[i:].copy(); t[0] = max(t[0], per / 2)   # opening trade
            return gross[i:], t, (None if bench is None else bench[i:]), (None if bench is None else np.zeros(d.size - i))
        return go

    d, (x,) = align((data["reversal"][0], data["reversal"][1]["ST_Rev"]))
    out["C27-MKT-01"] = dict(dates=d, start=199101, warm=0, run=fixed(d, x, 4.0, False))
    for key, name, start in (("value", "C29-MKT-01", 199301), ("profit", "C29-MKT-02", 201401)):
        q, c = data[key]
        d, (hi, lo) = align((q, c["Hi 20"]), (q, c["Lo 20"]))
        out[name] = dict(dates=d, start=start, warm=0, run=fixed(d, hi - lo, 4.0, True))
    q, c = data["variance"]
    d, (lo, b, m) = align((q, c["Lo 20"]), (fd, rf), (fd, mkt))
    out["C29-MKT-03"] = dict(dates=d, start=200701, warm=0, run=fixed(d, lo - b, 2.0, False, m))
    for name, fk, mk, col in (("C29-MKT-04", "factors", "momentum", "Mom"),
                              ("C29-MKT-05", "dev_factors", "dev_momentum", "WML")):
        q, c = data[fk]; mq, mc = data[mk]
        d, (h, r, w) = align((q, c["HML"]), (q, c["RMW"]), (mq, mc[col]))
        g = (h + r + w) / 3
        traded = 4 / 3 + np.where(d % 100 == 7, 8 / 3, 0.0)
        def go(i, g=g, traded=traded):
            t = traded[i:].copy(); t[0] = max(t[0], 2.0)
            return g[i:], t, None, None
        out[name] = dict(dates=d, start=201401, warm=0, run=go)
    return out


def evaluate(data):
    rows = {}
    for name, t in tests(data).items():
        d = t["dates"]; main = int(np.searchsorted(d, t["start"]))
        if main >= d.size or d[main] != t["start"] or main < t["warm"]:
            raise ValueError(f"{name}: main window unavailable")
        row = {}
        for label, i, stop in (("main", main, None), ("before", t["warm"], main), ("all", t["warm"], None)):
            g, tr, bg, bt = t["run"](i)
            n = None if stop is None else stop - i
            g, tr = g[:n], tr[:n]
            if g.size < 24:
                row[label] = None; continue
            part = {"from": int(d[i]), "to": int(d[i + g.size - 1]), "months": int(g.size),
                    "traded_per_year": float(tr.mean() * 12)}
            for bps in (0, 10, 25):
                part[f"net{bps}"] = stats(g - bps / 1e4 * tr)
            net = g - 1e-3 * tr
            if bg is None:
                part["t"], part["p"] = nw_mean(net); part["primary"] = part["net10"]["mean"]
                part["break_even_bps"] = float(g.mean() / tr.mean() * 1e4)
            else:
                bench = bg[:n] - 1e-3 * bt[:n]
                part["benchmark"] = stats(bench)
                part["primary"], part["p"] = sharpe_test(net, bench)
            row[label] = part
        rows[name] = row
    for (name, row), p in zip(rows.items(), holm([r["main"]["p"] for r in rows.values()])):
        row["holm_p"] = float(p); v = row["main"]["primary"]
        row["verdict"] = "Not supported" if v <= 0 else "Supported" if p < .05 else "Positive, inconclusive"
    return rows
