"""Reproduce the two Chapter 12 protocols. No external data or random draws."""
import csv
import itertools
import json
from pathlib import Path

import cvxpy as cp
import numpy as np
from evoquant.optimization import simplex_quadratic

ROOT = Path(__file__).resolve().parent


def instance(n):
    d = np.geomspace(1, 10, n)
    truth = np.zeros(n)
    truth[::2] = 2/n
    b = d*truth - .1*(truth == 0)
    return d, b, truth


def value(w, d, b):
    return float((d*w) @ w / 2 - b @ w)


def continuous(n, history):
    d, b, truth = instance(n)
    opt = value(truth, d, b)
    rows = []
    for method in ("projected", "admm", "clarabel"):
        if method == "clarabel":
            x = cp.Variable(n)
            objective = cp.sum(cp.multiply(d, cp.square(x)))/2 - b @ x
            problem = cp.Problem(cp.Minimize(objective), [x >= 0, cp.sum(x) == 1])
            problem.solve(solver="CLARABEL")
            if problem.status != cp.OPTIMAL:
                raise RuntimeError(problem.status)
            w, iterations = x.value, problem.solver_stats.num_iters
        else:
            w, gaps = simplex_quadratic(d, b, method)
            iterations = len(gaps)-1
            history.extend((n, method, k, gap) for k, gap in enumerate(gaps))
        g = d*w-b
        rows.append(dict(n=n, method=method, iterations=iterations,
                         excess=value(w,d,b)-opt, gap=float(g@w-g.min()),
                         feasibility=float(max(abs(w.sum()-1), -w.min(), 0)),
                         weight_error=float(np.max(abs(w-truth)))))
    return rows


def discrete():
    d, b, truth = instance(8)
    candidates = []
    for i, j in itertools.combinations(range(8), 2):
        wi = np.clip((d[j]+b[i]-b[j])/(d[i]+d[j]), 0, 1)
        w = np.zeros(8)
        w[[i,j]] = [wi, 1-wi]
        candidates.append((value(w,d,b), [i,j], float(wi)))
    best, pair, wi = min(candidates)
    reward = np.array([4., 3., 2., 1.])
    cap = np.array([.4, .45, .75, .7])
    w, y = cp.Variable(4), cp.Variable(4, boolean=True)
    problem = cp.Problem(cp.Maximize(reward@w), [w>=0, cp.sum(w)==1,
                         w<=cp.multiply(cap,y), cp.sum(y)<=2])
    problem.solve(solver="SCIPY")
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(problem.status)
    feasible = []
    for i,j in itertools.combinations(range(4), 2):
        if cap[i]+cap[j]>=1:
            feasible.append(reward[i]*cap[i]+reward[j]*(1-cap[i]))
    if abs(max(feasible)-problem.value)>1e-8:
        raise AssertionError("MILP disagrees with enumeration")
    return dict(qp_lower=value(truth,d,b), sparse_value=best, pair=pair,
                first_weight=wi, milp_value=float(problem.value),
                milp_weights=w.value.tolist(), enumeration=float(max(feasible)))


if __name__ == "__main__":
    history = []
    rows = [row for n in (8,32,128) for row in continuous(n, history)]
    results = dict(continuous=rows, discrete=discrete())
    (ROOT/"results.json").write_text(json.dumps(results, indent=2)+"\n")
    with (ROOT/"trajectory.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["dimension","method","iteration","gap"])
        writer.writerows(history)
