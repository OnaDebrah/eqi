#!/usr/bin/env python3
"""Synthetic regularization comparison using only Python's standard library."""
import json
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 500051
REPS = 30
LAMBDA_GRID = (0.01, 0.08, 0.32)
NOISES = (0.5, 1.2)
DESIGNS = ((16, 80, 50, 250), (40, 30, 30, 250))  # p, train, validation, test


def mean(xs):
    return sum(xs) / len(xs)


def pct(xs, q):
    ys = sorted(xs)
    t = (len(ys)-1)*q
    lo, hi = math.floor(t), math.ceil(t)
    return ys[lo] if lo == hi else ys[lo] + (t-lo)*(ys[hi]-ys[lo])


def interval(xs):
    return [pct(xs, .025), pct(xs, .975)]


def solve(a, b):
    n = len(b)
    m = [list(a[i]) + [b[i]] for i in range(n)]
    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(m[i][k]))
        if abs(m[pivot][k]) < 1e-12:
            raise ArithmeticError("singular system")
        m[k], m[pivot] = m[pivot], m[k]
        scale = m[k][k]
        for j in range(k, n+1):
            m[k][j] /= scale
        for i in range(n):
            if i == k:
                continue
            f = m[i][k]
            if f:
                for j in range(k, n+1):
                    m[i][j] -= f*m[k][j]
    return [m[i][n] for i in range(n)]


def make_block(rng, n, p):
    groups = p // 4
    beta = [0.0] * p
    for j, value in enumerate((0.8, -0.6, 0.5, -0.7)):
        beta[j*4] = value
    xs, signal, noise = [], [], []
    for _ in range(n):
        common = [rng.gauss(0, 1) for _ in range(groups)]
        row = []
        for j in range(p):
            row.append(.8*common[j//4] + .6*rng.gauss(0, 1))
        xs.append(row)
        signal.append(sum(row[j]*beta[j] for j in range(p)))
        noise.append(rng.gauss(0, 1))
    return xs, signal, noise


def standardize(train_x, other_xs):
    n, p = len(train_x), len(train_x[0])
    mu = [sum(row[j] for row in train_x)/n for j in range(p)]
    scale = []
    for j in range(p):
        v = sum((row[j]-mu[j])**2 for row in train_x)/n
        scale.append(math.sqrt(v) if v > 1e-14 else 1.0)
    return [[[(row[j]-mu[j])/scale[j] for j in range(p)] for row in block]
            for block in (train_x, *other_xs)]


def gram_and_cross(x, y):
    n, p = len(x), len(x[0])
    gram = [[0.0]*p for _ in range(p)]
    cross = [0.0]*p
    for row, target in zip(x, y):
        for j in range(p):
            cross[j] += row[j]*target/n
            for k in range(j, p):
                gram[j][k] += row[j]*row[k]/n
    for j in range(p):
        for k in range(j):
            gram[j][k] = gram[k][j]
    return gram, cross


def fit_penalized(gram, cross, lam, method):
    p = len(cross)
    beta = [0.0]*p
    partial = list(cross)
    l1 = lam if method == "lasso" else (0.5*lam if method == "elastic_net" else 0.0)
    l2 = lam if method == "ridge" else (0.5*lam if method == "elastic_net" else 0.0)
    for _ in range(250):
        change = 0.0
        for j in range(p):
            rho = partial[j] + gram[j][j]*beta[j]
            if rho > l1:
                value = (rho-l1)/(gram[j][j]+l2)
            elif rho < -l1:
                value = (rho+l1)/(gram[j][j]+l2)
            else:
                value = 0.0
            change = max(change, abs(value-beta[j]))
            delta = value-beta[j]
            beta[j] = value
            if delta:
                for k in range(p):
                    partial[k] -= delta*gram[k][j]
        if change < 1e-8:
            break
    return beta


def fit_ols(train_x, train_y):
    n, p = len(train_x), len(train_x[0])
    ybar = mean(train_y)
    yc = [v-ybar for v in train_y]
    if p <= n:
        a = [[sum(train_x[i][j]*train_x[i][k] for i in range(n))
              for k in range(p)] for j in range(p)]
        b = [sum(train_x[i][j]*yc[i] for i in range(n)) for j in range(p)]
        # A tiny numerical diagonal is used only to stabilize the finite solve.
        for j in range(p):
            a[j][j] += 1e-10
        beta = solve(a, b)
    else:
        a = [[sum(train_x[i][j]*train_x[k][j] for j in range(p))
              for k in range(n)] for i in range(n)]
        for i in range(n):
            a[i][i] += 1e-10
        dual = solve(a, yc)
        beta = [sum(train_x[i][j]*dual[i] for i in range(n)) for j in range(p)]
    return ybar, beta


def predict(x, ybar, beta):
    return [ybar+sum(a*b for a, b in zip(row, beta)) for row in x]


def mse(actual, forecast):
    return sum((a-b)**2 for a, b in zip(actual, forecast))/len(actual)


def run_condition(p, train, valid, test, noise_sd):
    xtr, xv, xt = standardize(train[0], (valid[0], test[0]))
    ytr = [s+noise_sd*e for s, e in zip(train[1], train[2])]
    yv = [s+noise_sd*e for s, e in zip(valid[1], valid[2])]
    yt = [s+noise_sd*e for s, e in zip(test[1], test[2])]
    ybar = mean(ytr)
    gram, cross = gram_and_cross(xtr, [y-ybar for y in ytr])

    result = {}
    y0, b0 = fit_ols(xtr, ytr)
    result["ols"] = {"test_mse": mse(yt, predict(xt, y0, b0))}
    for method in ("ridge", "lasso", "elastic_net"):
        candidates = []
        for lam in LAMBDA_GRID:
            b = fit_penalized(gram, cross, lam, method)
            pv = predict(xv, ybar, b)
            candidates.append((mse(yv, pv), lam, b))
        chosen = min(candidates, key=lambda a: (a[0], a[1]))
        weakest = next(c for c in candidates if c[1] == LAMBDA_GRID[0])
        result[method] = {
            "selected_lambda": chosen[1],
            "test_mse": mse(yt, predict(xt, ybar, chosen[2])),
            "weakest_lambda_test_mse": mse(yt, predict(xt, ybar, weakest[2])),
        }
    return result


def main():
    rng = random.Random(SEED)
    records = {}
    for p, ntr, nval, nte in DESIGNS:
        records[f"p{p}_noise{NOISES[0]}"] = []
        records[f"p{p}_noise{NOISES[1]}"] = []
        for _ in range(REPS):
            train = make_block(rng, ntr, p)
            valid = make_block(rng, nval, p)
            test = make_block(rng, nte, p)
            for noise in NOISES:
                key = f"p{p}_noise{noise}"
                records[key].append(run_condition(p, train, valid, test, noise))
    summary = {}
    for key, reps in records.items():
        summary[key] = {}
        summary[key]["paired_vs_ols"] = {}
        for regularized in ("ridge", "lasso", "elastic_net"):
            delta = [r[regularized]["test_mse"]-r["ols"]["test_mse"] for r in reps]
            summary[key]["paired_vs_ols"][regularized] = {
                "mean_regularized_minus_ols_mse": mean(delta),
                "interval": interval(delta),
            }
        for method in ("ols", "ridge", "lasso", "elastic_net"):
            vals = [r[method]["test_mse"] for r in reps]
            cell = {"mean_test_mse": mean(vals), "median_test_mse": pct(vals, .5),
                    "test_mse_percentile_95_interval": interval(vals)}
            if method != "ols":
                chosen = [r[method]["selected_lambda"] for r in reps]
                weak = [r[method]["weakest_lambda_test_mse"] for r in reps]
                delta = [v-w for v, w in zip(vals, weak)]
                cell["selected_lambda_counts"] = {
                    str(lam): chosen.count(lam) for lam in LAMBDA_GRID}
                cell["selected_minus_weakest_penalty_mse"] = {
                    "mean": mean(delta), "interval": interval(delta)}
            summary[key][method] = cell
    comparisons = {}
    for p, *_ in DESIGNS:
        low = records[f"p{p}_noise{NOISES[0]}"]
        high = records[f"p{p}_noise{NOISES[1]}"]
        comparisons[f"p{p}"] = {}
        for method in ("ols", "ridge", "lasso", "elastic_net"):
            diffs = [h[method]["test_mse"]-l[method]["test_mse"]
                     for l, h in zip(low, high)]
            comparisons[f"p{p}"][method] = {"high_minus_low_noise_mean": mean(diffs),
                                               "interval": interval(diffs)}
    output = {"experiment_id": "C50-SHRINK-02", "seed": SEED,
              "replications_per_condition": REPS,
              "designs": {f"p{p}": {"n_train": ntr, "n_validation": nv,
                                      "n_test": nt} for p,ntr,nv,nt in DESIGNS},
              "summary": summary, "paired_noise_comparisons": comparisons,
              "scope": "Synthetic Monte Carlo only; no market data or investable-return claim."}
    (HERE/"results.json").write_text(json.dumps(output, indent=2)+"\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
