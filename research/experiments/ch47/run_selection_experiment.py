"""Selection inflation under a global null; standard library only."""
from __future__ import annotations
import json
import math
import random
from pathlib import Path

M = 10_000
N_TRAIN = 252
N_HOLDOUT = 252
N_HOLDOUT_PATHS = 100
SIGMA = 0.01
TRAIN_SEED = 472047
HOLDOUT_SEED = 847201
CHECKPOINTS = (1, 10, 100, 1_000, 10_000)
OUT = Path(__file__).with_name("results.json")


def sample_sharpe(x):
    avg = sum(x) / len(x)
    variance = sum((v-avg)**2 for v in x) / (len(x)-1)
    return avg / math.sqrt(variance) if variance > 0 else 0.0


def quantile(values, p):
    xs = sorted(values)
    pos = p * (len(xs)-1)
    lo = int(pos)
    hi = min(lo+1, len(xs)-1)
    return xs[lo] + (pos-lo) * (xs[hi]-xs[lo])


def main():
    train_rng = random.Random(TRAIN_SEED)
    candidates = []
    maxima = {}
    best_sr = -float("inf")
    best_id = None
    for j in range(M):
        x = [train_rng.gauss(0.0, SIGMA) for _ in range(N_TRAIN)]
        sr = math.sqrt(252.0) * sample_sharpe(x)
        candidates.append(sr)
        if sr > best_sr:
            best_sr, best_id = sr, j
        count = j + 1
        if count in CHECKPOINTS:
            maxima[str(count)] = {"candidate_id_zero_based": best_id,
                                  "max_annualized_sharpe": best_sr}
    holdout_rng = random.Random(HOLDOUT_SEED)
    holdout = []
    for _ in range(N_HOLDOUT_PATHS):
        y = [holdout_rng.gauss(0.0, SIGMA) for _ in range(N_HOLDOUT)]
        holdout.append(math.sqrt(252.0) * sample_sharpe(y))
    result = {
        "experiment_id": "C47-SELECT-01",
        "data_type": "synthetic_global_null",
        "parameters": {
            "candidate_count": M,
            "training_observations": N_TRAIN,
            "holdout_observations_per_path": N_HOLDOUT,
            "holdout_paths": N_HOLDOUT_PATHS,
            "true_daily_mean": 0.0,
            "daily_standard_deviation": SIGMA,
            "training_seed": TRAIN_SEED,
            "holdout_seed": HOLDOUT_SEED,
        },
        "nested_search_maxima": maxima,
        "selected_candidate_id_zero_based": best_id,
        "selected_training_annualized_sharpe": best_sr,
        "selected_holdout_annualized_sharpe_distribution": {
            "mean": sum(holdout)/len(holdout),
            "median": quantile(holdout, .5),
            "q05": quantile(holdout, .05),
            "q95": quantile(holdout, .95),
            "values": holdout,
        },
        "interpretation": "Synthetic selection-mechanics illustration only; candidate strategies and all holdout paths have zero true mean.",
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"maxima": maxima,
                      "selected_training_sharpe": best_sr,
                      "holdout_mean": sum(holdout)/len(holdout),
                      "holdout_median": quantile(holdout, .5),
                      "holdout_q05": quantile(holdout, .05),
                      "holdout_q95": quantile(holdout, .95)}, indent=2))

if __name__ == "__main__":
    main()
