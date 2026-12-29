"""Deterministic synthetic demonstration of dependence, sample length, and benchmarks."""
from __future__ import annotations
import json
import math
import random
from pathlib import Path

SEEDS = 200
MAX_LAG = 12
PER_YEAR = 252
YEARS = 20
PHI = 0.35
MU = 0.0002
SIGMA = 0.01
OUT = Path(__file__).with_name("results.json")


def sample_sd(x):
    m = sum(x) / len(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))


def sharpe(x):
    return (sum(x) / len(x)) / sample_sd(x)


def acov(x, lag):
    m = sum(x) / len(x)
    return sum((x[t] - m) * (x[t-lag] - m) for t in range(lag, len(x))) / len(x)


def annualized_hac_sharpe(x, periods=PER_YEAR, max_lag=MAX_LAG):
    """Horizon ratio from sample autocovariances; diagnostic, not CI."""
    m = sum(x) / len(x)
    denom2 = periods * acov(x, 0)
    for k in range(1, min(max_lag, periods - 1) + 1):
        denom2 += 2.0 * (periods-k) * acov(x, k)
    if denom2 <= 0:
        return None
    return periods * m / math.sqrt(denom2)


def max_drawdown(x):
    wealth = peak = 1.0
    worst = 0.0
    for r in x:
        wealth *= 1.0 + r
        peak = max(peak, wealth)
        worst = max(worst, 1.0 - wealth / peak)
    return worst


def generate(seed, phi):
    rng = random.Random(seed)
    prev = MU
    # Innovation scale makes the stationary AR(1) standard deviation SIGMA.
    innovation_sd = SIGMA * math.sqrt(1.0 - phi * phi)
    out = []
    for _ in range(YEARS * PER_YEAR):
        prev = MU + phi * (prev - MU) + rng.gauss(0.0, innovation_sd)
        out.append(prev)
    return out


def quantiles(xs):
    xs = sorted(xs)
    def q(p):
        at = p * (len(xs) - 1)
        lo = int(at); hi = min(lo + 1, len(xs) - 1)
        return xs[lo] + (at - lo) * (xs[hi] - xs[lo])
    return {"q05": q(.05), "median": q(.5), "q95": q(.95), "sd_across_seeds": sample_sd(xs)}


def main():
    samples = {"iid": [], "ar1": []}
    for seed in range(SEEDS):
        samples["iid"].append(generate(seed, 0.0))
        samples["ar1"].append(generate(seed, PHI))
    by_process = {}
    for name, paths in samples.items():
        windows = {}
        for years in (1, 5, 20):
            conventional, adjusted, drawdowns, cumulative = [], [], [], []
            for path in paths:
                x = path[:years * PER_YEAR]
                conventional.append(math.sqrt(PER_YEAR) * sharpe(x))
                adj = annualized_hac_sharpe(x)
                if adj is not None:
                    adjusted.append(adj)
                drawdowns.append(max_drawdown(x))
                cumulative.append(math.prod(1.0 + v for v in x) - 1.0)
            windows[str(years)] = {
                "n_observations": years * PER_YEAR,
                "naive_annualized_sharpe": quantiles(conventional),
                "autocovariance_annualized_sharpe": quantiles(adjusted),
                "max_drawdown_fraction": quantiles(drawdowns),
                "cumulative_return": quantiles(cumulative),
            }
        example = paths[0]
        by_process[name] = {
            "phi": 0.0 if name == "iid" else PHI,
            "empirical_lag1_autocorrelation_seed0": sum(
                (example[i]-sum(example)/len(example)) *
                (example[i-1]-sum(example)/len(example))
                for i in range(1, len(example))) /
                sum((v-sum(example)/len(example))**2 for v in example),
            "windows": windows,
        }

    # Benchmark sensitivity on one fixed AR(1) path. Market benchmark is a
    # distinct synthetic stream with an explicitly generated correlation proxy.
    portfolio = samples["ar1"][0]
    rng = random.Random(9001)
    market = [0.00015 + 0.5 * (r - MU) + rng.gauss(0, SIGMA * math.sqrt(.75))
              for r in portfolio]
    def active_summary(benchmark):
        active = [p-b for p, b in zip(portfolio, benchmark)]
        return {
            "arithmetic_active_mean_per_period": sum(active)/len(active),
            "tracking_error_per_period": sample_sd(active),
            "information_ratio_periodic": sharpe(active),
            "annualized_iid_information_ratio": math.sqrt(PER_YEAR)*sharpe(active),
        }
    result = {
        "experiment_id": "C46-METRIC-01",
        "data_type": "synthetic_only",
        "parameters": {"seeds": SEEDS, "max_autocovariance_lag": MAX_LAG, "periods_per_year": PER_YEAR,
                       "years": YEARS, "phi": PHI, "mean_per_period": MU,
                       "stationary_sd_per_period": SIGMA, "python_random_seed_schedule": "0..199"},
        "by_process": by_process,
        "benchmark_comparison_seed0": {
            "cash_benchmark": active_summary([0.0] * len(portfolio)),
            "synthetic_market_benchmark": active_summary(market),
            "market_construction": "0.00015 + 0.5*(portfolio_return - 0.0002) + independent Gaussian noise; fixed RNG seed 9001",
        },
        "interpretation": "Synthetic estimator demonstration only; not evidence of investable performance or realistic market dependence.",
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(OUT)
    print(json.dumps({k: {w: v["naive_annualized_sharpe"] for w, v in d["windows"].items()}
                      for k, d in by_process.items()}, indent=2))

if __name__ == "__main__":
    main()
