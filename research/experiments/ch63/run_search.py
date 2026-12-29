#!/usr/bin/env python3
"""C63-SEARCH-01: preregistered synthetic alpha-search illustration.

Standard-library only. The runner contains no market data and calls no LLM.
"""
from __future__ import annotations

import csv
import json
import math
import random
import statistics
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 630063
REPLICATIONS = 200
T = 600
N_FEATURES = 4
PHI = 0.30
NOISE_SD = 0.02
PLANTED_BETA = 0.004
WINDOWS = (1, 2, 4, 8)
SIGNS = (-1, 1)
TRAIN = tuple(range(40, 340))
HOLDOUT = tuple(range(380, 580))
BUDGET = 24
METHODS = ("manual", "random", "genetic")
ENVIRONMENTS = ("all_null", "planted_signal")
MASTER = random.Random(SEED)


def mean(xs):
    return statistics.fmean(xs)


def sample_sd(xs):
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def mean_summary(xs):
    m = mean(xs)
    half = 1.972 * sample_sd(xs) / math.sqrt(len(xs))  # t critical, df=199
    return {"mean": m, "sample_sd": sample_sd(xs), "ci95": [m-half, m+half]}


def wilson(successes, n):
    z = 1.96
    p = successes / n
    den = 1.0 + z*z/n
    center = (p + z*z/(2*n))/den
    half = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return [max(0.0, center-half), min(1.0, center+half)]


def catalog():
    return [(feature, window, sign)
            for feature in range(N_FEATURES)
            for window in WINDOWS
            for sign in SIGNS]


CATALOG = catalog()
TRUE_CANDIDATE = (0, 1, 1)
# Fixed, predeclared list: all signed windows for features 0 and 1,
# plus windows 1, 2, 4 for feature 2 and window 1 for feature 3.
MANUAL = ([ (feature, window, sign)
            for feature in (0, 1)
            for window in WINDOWS
            for sign in SIGNS ]
          + [ (2, window, sign)
              for window in WINDOWS[:3]
              for sign in SIGNS ]
          + [ (3, 1, sign) for sign in SIGNS ])
assert len(MANUAL) == BUDGET and len(set(MANUAL)) == BUDGET


def generate_panel(rng, signal_present):
    # Unit-variance stationary Gaussian AR(1) features.
    innov_sd = math.sqrt(1.0-PHI*PHI)
    features = []
    for _ in range(N_FEATURES):
        series = [rng.gauss(0.0, 1.0)]
        for _t in range(1, T):
            series.append(PHI*series[-1] + rng.gauss(0.0, innov_sd))
        features.append(series)
    returns = [0.0]
    beta = PLANTED_BETA if signal_present else 0.0
    for t in range(1, T):
        returns.append(beta*features[0][t-1] + rng.gauss(0.0, NOISE_SD))
    return features, returns


def candidate_signal(candidate, features):
    feature, window, sign = candidate
    x = features[feature]
    out = [0.0] * T
    for t in range(window, T):
        out[t] = sign * math.fsum(x[t-window:t])/window
    return out


def corr(xs, ys, indices):
    xv = [xs[t] for t in indices]
    yv = [ys[t] for t in indices]
    mx, my = mean(xv), mean(yv)
    ssx = math.fsum((v-mx)**2 for v in xv)
    ssy = math.fsum((v-my)**2 for v in yv)
    if ssx <= 1e-24 or ssy <= 1e-24:
        return 0.0
    return math.fsum((x-mx)*(y-my) for x, y in zip(xv, yv))/math.sqrt(ssx*ssy)


def t_like(candidate, features, returns, indices):
    rho = max(-0.999999999, min(0.999999999,
              corr(candidate_signal(candidate, features), returns, indices)))
    n = len(indices)
    return rho*math.sqrt((n-2)/(1.0-rho*rho))


def mutate(parent, rng):
    feature, window, sign = parent
    gene = rng.randrange(3)
    if gene == 0:
        choices = [v for v in range(N_FEATURES) if v != feature]
        feature = rng.choice(choices)
    elif gene == 1:
        choices = [v for v in WINDOWS if v != window]
        window = rng.choice(choices)
    else:
        sign = -sign
    return feature, window, sign


def one_method(method, rng, features, returns):
    if method == "manual":
        proposed = list(MANUAL)
    elif method == "random":
        proposed = rng.sample(CATALOG, BUDGET)
    else:
        # Toy GP: score an initial population, then select parents only from
        # evaluated candidates. Every offspring consumes one budget slot.
        proposed = rng.sample(CATALOG, 8)
        scores = [t_like(c, features, returns, TRAIN) for c in proposed]
        population = list(proposed)
        while len(proposed) < BUDGET:
            tournament_idx = rng.sample(range(len(population)), min(3, len(population)))
            parent = max(tournament_idx, key=lambda j: scores[j])
            child = mutate(population[parent], rng)
            proposed.append(child)
            scores.append(t_like(child, features, returns, TRAIN))
            population.append(child)
        winning_idx = max(range(len(proposed)), key=lambda j: scores[j])
        winning = proposed[winning_idx]
        train_score = scores[winning_idx]
    if method != "genetic":
        scores = [t_like(c, features, returns, TRAIN) for c in proposed]
        winning_idx = max(range(len(proposed)), key=lambda j: scores[j])
        winning = proposed[winning_idx]
        train_score = scores[winning_idx]
    return {
        "winner": winning,
        "train_t": train_score,
        "holdout_t": t_like(winning, features, returns, HOLDOUT),
        "proposals": len(proposed),
        "unique_proposals": len(set(proposed)),
        "true_candidate_in_proposals": TRUE_CANDIDATE in proposed,
        "exact_signal_recovery": winning == TRUE_CANDIDATE,
    }


def fmt(mean_value, ci):
    return ("\\shortstack{" + f"{mean_value:.2f}" + "\\\\{" +
            f"[{ci[0]:.2f}, {ci[1]:.2f}]" + "}" + "}")


def write_table_cell(path, summary):
    path.write_text(fmt(summary["mean"], summary["ci95"]) + "\n")


def write_summary_table(summary):
    lines = [
        r"\small",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Environment & Method & Development $t$ & Holdout $t$ & Exact recovery \\",
        r"\midrule",
    ]
    env_labels = (("all_null", "Null"), ("planted_signal", "Planted signal"))
    for env_key, env_label in env_labels:
        for method in METHODS:
            item = summary[env_key][method]
            dev = fmt(item["train_t"]["mean"], item["train_t"]["ci95"])
            test = fmt(item["holdout_t"]["mean"], item["holdout_t"]["ci95"])
            if env_key == "planted_signal":
                rate = 100.0*item["exact_signal_recovery_rate"]
                ci = [100.0*v for v in item["exact_signal_recovery_wilson95"]]
                recovery = "\\shortstack{"+f"{rate:.1f}\\%"+"\\\\{"+f"[{ci[0]:.1f}, {ci[1]:.1f}]\\%"+"}"+"}"
            else:
                recovery = "---"
            lines.append(f"{env_label} & {method.title()} & {dev} & {test} & {recovery} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (HERE/"table.tex").write_text("\n".join(lines)+"\n")


def figure_tex(summary):
    # Null-only plot: each method's selected development and locked holdout t.
    # Fixed axis [-2, 6], zero at x=58mm, 9mm per t unit.
    lines = [
        r"\centering", r"\setlength{\unitlength}{1mm}",
        r"\begin{picture}(122,83)",
        r"\put(8,78){\makebox(106,4){Null environment: development maximum and selected holdout statistic}}",
        r"\put(40,10){\line(1,0){72}}", r"\put(58,10){\line(0,1){59}}",
    ]
    for value, label in ((-2, "-2"), (0, "0"), (2, "2"), (4, "4"), (6, "6")):
        x = 58 + 9*value
        lines.append(rf"\put({x},8){{\line(0,1){{4}}}}")
        lines.append(rf"\put({x-2},3){{\makebox(5,4){{{label}}}}}")
    rows = (("M-dev", "manual", "train_t", 63),
            ("M-test", "manual", "holdout_t", 56),
            ("R-dev", "random", "train_t", 45),
            ("R-test", "random", "holdout_t", 38),
            ("GP-dev", "genetic", "train_t", 27),
            ("GP-test", "genetic", "holdout_t", 20))
    for label, method, field, y in rows:
        value = summary["all_null"][method][field]["mean"]
        width = abs(value)*9.0
        x = 58 if value >= 0 else 58-width
        # A narrow visible marker represents values very near zero.
        width = max(width, 0.35)
        lines.append(rf"\put(1,{y}){{\makebox(34,4)[r]{{{label}}}}}")
        lines.append(rf"\put({x:.2f},{y}){{\rule{{{width:.2f}mm}}{{3mm}}}}")
    lines += [
        r"\put(50,0){\makebox(32,4){t-like statistic}}",
        r"\end{picture}",
    ]
    return "\n".join(lines) + "\n"


def main():
    start = time.perf_counter()
    rows = []
    for environment in ENVIRONMENTS:
        signal_present = environment == "planted_signal"
        for rep in range(REPLICATIONS):
            rng = random.Random(MASTER.getrandbits(64))
            features, returns = generate_panel(rng, signal_present)
            for method in METHODS:
                # Independent proposal RNG streams, paired on the same panel.
                proposer_rng = random.Random(MASTER.getrandbits(64))
                result = one_method(method, proposer_rng, features, returns)
                rows.append({
                    "environment": environment,
                    "replication": rep,
                    "method": method,
                    "train_t": result["train_t"],
                    "holdout_t": result["holdout_t"],
                    "holdout_abs_t_gt_1_96": abs(result["holdout_t"]) > 1.96,
                    "holdout_positive": result["holdout_t"] > 0.0,
                    "exact_signal_recovery": result["exact_signal_recovery"],
                    "true_candidate_in_proposals": result["true_candidate_in_proposals"],
                    "unique_proposals": result["unique_proposals"],
                    "proposals": result["proposals"],
                    "winner_feature": result["winner"][0],
                    "winner_window": result["winner"][1],
                    "winner_sign": result["winner"][2],
                })

    summary = {}
    for environment in ENVIRONMENTS:
        summary[environment] = {}
        for method in METHODS:
            group = [r for r in rows if r["environment"] == environment and r["method"] == method]
            train = mean_summary([r["train_t"] for r in group])
            holdout = mean_summary([r["holdout_t"] for r in group])
            summary[environment][method] = {
                "train_t": train,
                "holdout_t": holdout,
                "holdout_abs_t_gt_1_96_rate": sum(r["holdout_abs_t_gt_1_96"] for r in group)/len(group),
                "holdout_abs_t_gt_1_96_wilson95": wilson(sum(r["holdout_abs_t_gt_1_96"] for r in group), len(group)),
                "holdout_positive_rate": sum(r["holdout_positive"] for r in group)/len(group),
                "unique_proposals_mean": mean([r["unique_proposals"] for r in group]),
                "exact_signal_recovery_rate": sum(r["exact_signal_recovery"] for r in group)/len(group),
                "exact_signal_recovery_wilson95": wilson(sum(r["exact_signal_recovery"] for r in group), len(group)),
                "true_candidate_inclusion_rate": sum(r["true_candidate_in_proposals"] for r in group)/len(group),
                "proposal_count_mean": mean([r["proposals"] for r in group]),
            }

    # Paired development-minus-holdout means across the same panels.
    paired = {}
    for environment in ENVIRONMENTS:
        paired[environment] = {}
        for method in METHODS:
            group = [r for r in rows if r["environment"] == environment and r["method"] == method]
            paired[environment][method] = mean_summary([abs(r["holdout_t"])-abs(r["train_t"]) for r in group])

    elapsed = time.perf_counter()-start
    output = {
        "experiment_id": "C63-SEARCH-01",
        "seed": SEED,
        "replications_per_environment": REPLICATIONS,
        "panel_size": T,
        "candidate_grammar_size": len(CATALOG),
        "proposal_budget_per_method_per_panel": BUDGET,
        "train_indices_inclusive": [TRAIN[0], TRAIN[-1]],
        "holdout_indices_inclusive": [HOLDOUT[0], HOLDOUT[-1]],
        "feature_ar1_phi": PHI,
        "innovation_sd": NOISE_SD,
        "planted_beta": PLANTED_BETA,
        "summary": summary,
        "paired_holdout_abs_minus_development_abs": paired,
        "runner_elapsed_seconds": elapsed,
        "scope": "E3 synthetic method illustration only; no market data, actual LLM, or investable-return claim.",
    }
    (HERE/"results.json").write_text(json.dumps(output, indent=2)+"\n")
    with (HERE/"replications.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    write_summary_table(summary)
    write_table_cell(HERE/"table_null_dev.tex", summary["all_null"]["genetic"]["train_t"])
    write_table_cell(HERE/"table_signal_dev.tex", summary["planted_signal"]["genetic"]["train_t"])
    write_table_cell(HERE/"table_null_test.tex", summary["all_null"]["genetic"]["holdout_t"])
    write_table_cell(HERE/"table_signal_test.tex", summary["planted_signal"]["genetic"]["holdout_t"])
    (HERE/"figure.tex").write_text(figure_tex(summary))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
