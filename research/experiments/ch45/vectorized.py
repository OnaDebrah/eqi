"""Array reference engine for C45-ENGINE-01. It shares no code with engine.cpp."""
import csv

import numpy as np


def load(path):
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))
    sessions = sorted({r["session"] for r in rows})
    names = sorted({r["instrument"] for r in rows})
    cell = {(r["session"], r["instrument"]): r for r in rows}

    def panel(field, kind):
        return np.array([[kind(cell[s, n][field] or 0) for n in names] for s in sessions])

    return (sessions, names, panel("open", float), panel("close", float),
            panel("volume", int), panel("target", int))


def simulate(opens, closes, volume, target, same_close, capped,
             cash=100_000.0, fee=1.0, half_spread=0.02):
    position = np.zeros(opens.shape[1], dtype=int)
    fills, marks = [], []
    last = len(opens) - 1
    for t in range(len(opens)):
        if (t < last) if same_close else (t > 0):
            goal = target[t] if same_close else target[t - 1]
            reference = closes[t] if same_close else opens[t]
            wanted = goal - position
            limit = volume[t] * 10 // 100 if capped else np.abs(wanted)
            traded = np.sign(wanted) * np.minimum(np.abs(wanted), limit)
            price = reference + np.sign(traded) * half_spread
            paid = traded * price + fee * (traded != 0)
            cash_after = cash - np.cumsum(paid)
            if (cash_after < 0).any():
                raise ValueError("cash would be negative")
            for i in np.flatnonzero(traded):
                held = position + np.where(np.arange(len(traded)) <= i, traded, 0)
                fills.append((t, int(i), int(wanted[i]), int(traded[i]),
                              float(price[i]), float(cash_after[i]), *map(int, held)))
            cash, position = float(cash_after[-1]), position + traded
        marks.append((t, cash, *map(int, position), float(cash + position @ closes[t])))
    return fills, marks
