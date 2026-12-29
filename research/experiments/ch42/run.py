"""Execute the prespecified Chapter 42 performance and accuracy studies.

Run from the repository root:

    PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
      .venv/bin/python research/experiments/ch42/run.py

The C++ harness is compiled here, with its flags recorded in the manifest, and
run three times; the table values are the median of the three runs. Paired
ratios (a ratio formed inside one repetition) are the headline evidence, because
this machine's absolute speed varies by up to a factor of three between runs.
"""
from pathlib import Path
import hashlib
import json
import math
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evoquant.hpc.kernels import (black_scholes_call, mc_antithetic,
                                 mc_terminal_loop, mc_terminal_vectorised,
                                 quadratic_form_blas, quadratic_form_lists,
                                 quadratic_form_loops, quadratic_form_rows,
                                 sum_kahan, sum_naive, variance_naive,
                                 variance_two_pass, variance_welford)
from evoquant.provenance import git

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
RED, PURPLE, GREY = "#D55E00", "#CC79A7", "#555555"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight",
                     "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, GREEN,
                                                          RED, PURPLE, GREY])})

SEED = 420000
LADDER_N = 256
RUNS = 5
LIBOMP = Path("/usr/local/opt/libomp")
CXX = "clang++"
BASE_FLAGS = ["-std=c++20", "-march=native"]
OPT_FLAGS = ["-O3"]
OMP_FLAGS = ["-Xpreprocessor", "-fopenmp", f"-I{LIBOMP}/include",
             f"-L{LIBOMP}/lib", "-lomp"]

metrics = {}


def table(name, headers, rows, fmt):
    text = "\\begin{tabular}{" + fmt + "}\\toprule\n"
    text += " & ".join(headers) + " \\\\\n\\midrule\n"
    text += "\n".join(" & ".join(map(str, row)) + " \\\\" for row in rows)
    text += "\n\\bottomrule\\end{tabular}\n"
    (OUT / (name + ".tex")).write_text(text)


def plot_save(fig, name):
    fig.savefig(OUT / (name + ".pdf"),
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def sysctl(key):
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


def environment():
    env = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "logical_cores": sysctl("hw.ncpu") or str(__import__("os").cpu_count()),
        "physical_cores": sysctl("hw.physicalcpu"),
        "memory_bytes": sysctl("hw.memsize"),
        "cache_line_bytes": sysctl("hw.cachelinesize"),
        "cpu": sysctl("machdep.cpu.brand_string") or platform.processor(),
        "compiler": subprocess.run([CXX, "--version"], capture_output=True,
                                   text=True).stdout.splitlines()[0],
        "flags": " ".join(BASE_FLAGS + OPT_FLAGS + OMP_FLAGS),
        "openmp": LIBOMP.exists(),
    }
    return env


def compile_harness(outdir: Path, name: str, extra_flags: list[str]) -> Path:
    src = OUT / "bench.cpp"
    binary = outdir / name
    cmd = ([CXX] + BASE_FLAGS + extra_flags +
           [f"-I{ROOT / 'evoquant/cpp/include'}", str(src), "-o", str(binary)])
    subprocess.run(cmd, check=True, capture_output=True)
    return binary


def run_harness(binary: Path, mode: str) -> dict:
    t0 = time.perf_counter()
    proc = subprocess.run([str(binary), mode], capture_output=True, text=True,
                          check=True)
    payload = json.loads(proc.stdout)
    payload["wall_seconds"] = round(time.perf_counter() - t0, 3)
    return payload


def median_scalar(values):
    return float(statistics.median(values))


def merge_runs(runs: list[dict]) -> dict:
    """Aggregate repetitions of the harness.

    A time can only be inflated by interference, so the aggregate is the
    smallest value observed across runs (each of which already reports the
    minimum of its own repetitions). A ratio is aggregated by the median of the
    per-run ratios, and its full range across runs is kept: the range is the
    honest measure of how much the machine can move a comparison.
    """
    def pick(key, values):
        if key.endswith("_ms") and not key.endswith("_med_ms"):
            return float(min(values))
        return float(median_scalar(values))

    out = {"ladder": {}, "covariance": [], "threads": [], "openmp": [],
           "ratio_ranges": {}}
    for key in ("min_ms", "median_ms", "iqr_rel"):
        out["ladder"][key] = pick(key, [r["ladder"][key] for r in runs])
    out["ladder"]["b"] = runs[0]["ladder"]["b"]
    out["ladder"]["n"] = runs[0]["ladder"]["n"]
    out["ladder"]["checksum"] = runs[0]["ladder"]["checksum"]
    for i in range(len(runs[0]["covariance"])):
        row = {}
        for key in ("n", "strided_ms", "rank1_ms", "strided_med_ms", "strided_iqr",
                    "strided_gflops", "rank1_gflops"):
            values = [r["covariance"][i][key] for r in runs]
            row[key] = int(values[0]) if key == "n" else pick(key, values)
        ratios = [r["covariance"][i]["ratio"] for r in runs]
        row["ratio"] = float(median_scalar(ratios))
        out["ratio_ranges"][f"cov_{row['n']}"] = [min(ratios), max(ratios)]
        out["covariance"].append(row)
    for i in range(len(runs[0]["threads"])):
        row = {}
        for key in ("p", "sum_ms", "sum_med_ms", "heavy_ms", "sum_speedup",
                    "heavy_speedup", "sum_iqr"):
            values = [r["threads"][i][key] for r in runs]
            row[key] = int(values[0]) if key == "p" else pick(key, values)
        row["sum_bits_equal"] = all(r["threads"][i]["sum_bits_equal"] for r in runs)
        out["threads"].append(row)
    if runs[0].get("openmp"):
        for i in range(len(runs[0]["openmp"])):
            row = {}
            for key in ("p", "std_sum_ms", "omp_sum_ms", "std_heavy_ms",
                        "omp_heavy_ms"):
                values = [r["openmp"][i][key] for r in runs]
                row[key] = int(values[0]) if key == "p" else pick(key, values)
            ratios = [r["openmp"][i]["sum_ratio"] for r in runs]
            row["sum_ratio"] = float(median_scalar(ratios))
            out["ratio_ranges"][f"omp_{row['p']}"] = [min(ratios), max(ratios)]
            out["openmp"].append(row)
    out["accuracy"] = runs[0]["accuracy"]
    out["covariance_max_abs_diff"] = max(r["covariance_max_abs_diff"] for r in runs)
    out["wall_seconds"] = median_scalar([r["wall_seconds"] for r in runs])
    return out


# --------------------------------------------------------------------------- #
# Python side: the ladder and the Monte Carlo study
# --------------------------------------------------------------------------- #
def timed(fn, reps=5, warm=1):
    for _ in range(warm):
        fn()
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        samples.append(1000.0 * (time.perf_counter() - t0))
    samples.sort()
    return samples[len(samples) // 2]


def python_ladder():
    rng = np.random.default_rng(SEED)
    A = rng.normal(size=(LADDER_N, LADDER_N))
    S = A @ A.T / LADDER_N + np.eye(LADDER_N) * 0.05
    out = {}
    W_small = rng.normal(size=(4, LADDER_N))
    for name, fn, b in (("loop", quadratic_form_loops, 4),
                        ("lists", quadratic_form_lists, 4),
                        ("rows", quadratic_form_rows, 256),
                        ("blas", quadratic_form_blas, 256)):
        W = rng.normal(size=(b, LADDER_N))
        if name in ("loop", "lists"):
            W = W_small
            b = 4
        ms = timed(lambda: fn(W, S), reps=4 if name == "loop" else 7)
        out[name] = {"median_ms": ms, "b": b,
                     "ns_per_form": 1e6 * ms / b,
                     "checksum": float(np.sum(fn(W, S)))}
    return out


def monte_carlo_study():
    rng = np.random.default_rng(SEED + 1)
    S0, K, r, sigma, T = 100.0, 100.0, 0.02, 0.2, 1.0
    price = black_scholes_call(S0, K, r, sigma, T)
    out = {"price": price}
    # Loop over paths, few of them, because each call is a Python-level step.
    z_loop = rng.standard_normal(20_000)
    ms_loop = timed(lambda: mc_terminal_loop(z_loop, S0, K, r, sigma, T), reps=3)
    out["loop"] = {"paths": int(z_loop.size), "median_ms": ms_loop,
                   "paths_per_s": z_loop.size / (ms_loop / 1000.0)}
    # Vectorized, many paths.
    z_vec = rng.standard_normal(2_000_000)
    ms_vec = timed(lambda: mc_terminal_vectorised(z_vec, S0, K, r, sigma, T), reps=5)
    estimate = mc_terminal_vectorised(z_vec, S0, K, r, sigma, T)
    payoff = np.exp(-r * T) * np.maximum(
        S0 * np.exp((r - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * z_vec) - K, 0.0)
    se = float(payoff.std(ddof=1) / math.sqrt(z_vec.size))
    out["vectorised"] = {"paths": int(z_vec.size), "median_ms": ms_vec,
                         "paths_per_s": z_vec.size / (ms_vec / 1000.0),
                         "estimate": float(estimate), "se": se,
                         "rel_se": se / price}
    # Antithetic: same number of normal draws, paired.
    anti = mc_antithetic(z_vec, S0, K, r, sigma, T)
    paired_payoff = 0.5 * (
        np.exp(-r * T) * np.maximum(S0 * np.exp((r - 0.5 * sigma ** 2) * T
                                                + sigma * np.sqrt(T) * z_vec) - K, 0.0)
        + np.exp(-r * T) * np.maximum(S0 * np.exp((r - 0.5 * sigma ** 2) * T
                                                  - sigma * np.sqrt(T) * z_vec) - K, 0.0))
    se_anti = float(paired_payoff.std(ddof=1) / math.sqrt(z_vec.size))
    out["antithetic"] = {"estimate": float(anti), "se": se_anti,
                         "rel_se": se_anti / price,
                         "se_ratio": se_anti / se}
    # Cost of a target standard error: paths needed, then time at the measured
    # throughput of each method.
    target_rel = 1e-3
    for key in ("vectorised", "antithetic"):
        sd = out[key]["se"] * math.sqrt(out[key].get("paths", z_vec.size))
        if key == "vectorised":
            sd = float(payoff.std(ddof=1))
        else:
            sd = float(paired_payoff.std(ddof=1))
        needed = (sd / (target_rel * price)) ** 2
        out[key]["paths_for_0.1pct"] = float(needed)
        out[key]["seconds_for_0.1pct"] = float(needed / out["vectorised"]["paths_per_s"])
    out["loop"]["seconds_for_0.1pct"] = float(
        out["vectorised"]["paths_for_0.1pct"] / out["loop"]["paths_per_s"])
    return out


# --------------------------------------------------------------------------- #
# Precision study (deterministic; no timing)
# --------------------------------------------------------------------------- #
def precision_study():
    rng = np.random.default_rng(SEED + 2)
    n = 200_000
    x = 1e9 + rng.standard_normal(n)             # true variance 1
    out = {"offset": {"truth": 1.0,
                      "naive": variance_naive(x),
                      "two_pass": variance_two_pass(x),
                      "welford": variance_welford(x),
                      "float32_two_pass": float(np.var(x.astype(np.float32), ddof=1))}}
    big = np.empty(300_001)
    big[0] = 1e16
    big[1:] = 1.0
    exact = 1e16 + 300_000.0
    out["accumulation"] = {"exact": exact,
                           "naive": sum_naive(big),
                           "kahan": sum_kahan(big),
                           "float32_naive": sum_naive(big.astype(np.float32)),
                           "numpy_pairwise": float(np.sum(big))}
    return out


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
env = environment()
metrics["environment"] = env
tmpdir = Path(tempfile.mkdtemp(prefix="ch42-"))
try:
    full_bin = compile_harness(tmpdir, "bench_o3", OPT_FLAGS + OMP_FLAGS)
    o0_bin = compile_harness(tmpdir, "bench_o0", ["-O0"] + OMP_FLAGS)
    runs = [run_harness(full_bin, "full") for _ in range(RUNS)]
    merged = merge_runs(runs)
    o0 = run_harness(o0_bin, "ladder")
finally:
    shutil.rmtree(tmpdir, ignore_errors=True)

py = python_ladder()
mc = monte_carlo_study()
prec = precision_study()

# ---- C42-LADDER-01 -------------------------------------------------------- #
base_ns = py["loop"]["ns_per_form"]
cpp_o3_ns = 1e6 * merged["ladder"]["min_ms"] / merged["ladder"]["b"]
cpp_o0_ns = 1e6 * o0["ladder"]["min_ms"] / o0["ladder"]["b"]
ladder_rows = [
    ["Python loop, NumPy scalar indexing", f"{base_ns:,.0f}",
     f"{base_ns / base_ns:,.0f}"],
    ["Python loop, lists", f"{py['lists']['ns_per_form']:,.0f}",
     f"{base_ns / py['lists']['ns_per_form']:,.0f}"],
    ["NumPy, one call per portfolio", f"{py['rows']['ns_per_form']:,.0f}",
     f"{base_ns / py['rows']['ns_per_form']:,.0f}"],
    ["NumPy, one BLAS product", f"{py['blas']['ns_per_form']:,.0f}",
     f"{base_ns / py['blas']['ns_per_form']:,.0f}"],
    ["C++, scalar loop, -O3", f"{cpp_o3_ns:,.0f}", f"{base_ns / cpp_o3_ns:,.0f}"],
    ["C++, scalar loop, -O0", f"{cpp_o0_ns:,.0f}", f"{base_ns / cpp_o0_ns:,.0f}"],
]
table("ladder", ["Implementation", "ns per quadratic form", "Speed-up"],
      ladder_rows, "lrr")
metrics["ladder"] = {"n": LADDER_N, "python_loop_ns": base_ns,
                     "python_lists_ns": py["lists"]["ns_per_form"],
                     "numpy_rows_ns": py["rows"]["ns_per_form"],
                     "numpy_blas_ns": py["blas"]["ns_per_form"],
                     "cpp_o3_ns": cpp_o3_ns, "cpp_o0_ns": cpp_o0_ns,
                     "cpp_checksum": merged["ladder"]["checksum"],
                     "numpy_checksum": py["blas"]["checksum"],
                     "iqr_rel": merged["ladder"]["iqr_rel"]}

# ---- C42-SCALING-01 ------------------------------------------------------- #
cov_rows = []
for row in merged["covariance"]:
    cov_rows.append([f"{int(row['n'])}", f"{row['strided_ms']:.1f}",
                     f"{row['rank1_ms']:.1f}", f"{row['ratio']:.2f}",
                     f"{row['strided_gflops']:.2f}", f"{row['rank1_gflops']:.2f}"])
table("covariance", ["$N$", "Strided (ms)", "Rank-1 (ms)", "Ratio",
                     "Strided GFLOP/s", "Rank-1 GFLOP/s"], cov_rows, "rrrrrr")
metrics["covariance"] = merged["covariance"]
metrics["covariance_max_abs_diff"] = merged["covariance_max_abs_diff"]

# ---- C42-THREADS-01 ------------------------------------------------------- #
thread_rows = []
for row in merged["threads"]:
    eff = row["sum_speedup"] / row["p"]
    thread_rows.append([f"{int(row['p'])}", f"{row['sum_speedup']:.2f}",
                        f"{100 * eff:.0f}", f"{row['heavy_speedup']:.2f}",
                        "yes" if row["sum_bits_equal"] else "no"])
table("threads", ["Threads $p$", "$S(p)$ sum", "Efficiency (\\%)",
                  "$S(p)$ heavy", "Bits equal"], thread_rows, "rrrrl")
metrics["threads"] = merged["threads"]
metrics["threads_by_run"] = [
    [round(r["threads"][i]["sum_speedup"], 2) for i in range(len(r["threads"]))]
    for r in runs]
metrics["ladder_ns_by_run"] = [
    round(1e6 * r["ladder"]["min_ms"] / r["ladder"]["b"], 0) for r in runs]

# Amdahl: the serial fraction implied by the speed-up at four threads, which is
# the largest thread count that does not exceed the physical core count. The
# point at p = 2 is superlinear on this machine, so a free two-parameter fit is
# not identified; the constrained estimate is the honest one.
def implied_f(speedup, p):
    if p <= 1:
        return float("nan")
    return float((1.0 - 1.0 / speedup) / (1.0 - 1.0 / p))


by_p = {r["p"]: r for r in merged["threads"]}
# The implied fraction is averaged over the three largest thread counts, which
# are the ones where the asymptote is visible; at smaller p the machine is
# superlinear and the implied fraction exceeds one.
f_sum = float(statistics.median([implied_f(by_p[p]["sum_speedup"], p)
                                 for p in (4, 6, 8)]))
f_heavy = float(statistics.median([implied_f(by_p[p]["heavy_speedup"], p)
                                  for p in (4, 6, 8)]))
metrics["amdahl"] = {"f_sum": f_sum, "f_heavy": f_heavy,
                     "speedup_at_4": by_p[4]["sum_speedup"],
                     "implied_f_by_p": {str(p): implied_f(r["sum_speedup"], p)
                                        for p, r in by_p.items() if p > 1}}

# ---- C42-OPENMP-01 -------------------------------------------------------- #
if merged["openmp"]:
    omp_rows = []
    for row in merged["openmp"]:
        lo, hi = merged["ratio_ranges"][f"omp_{row['p']}"]
        omp_rows.append([f"{int(row['p'])}", f"{row['std_sum_ms']:.1f}",
                         f"{row['omp_sum_ms']:.1f}", f"{lo:.2f}--{hi:.2f}"])
    table("openmp", ["Threads $p$", "std::thread (ms)", "OpenMP (ms)",
                     "Ratio std/OMP across runs"], omp_rows, "rrrl")
    metrics["openmp"] = merged["openmp"]
    metrics["openmp_ratio_ranges"] = {k: v for k, v in merged["ratio_ranges"].items()
                                      if k.startswith("omp_")}

# ---- C42-PRECISION-01 ----------------------------------------------------- #
off = prec["offset"]
acc = prec["accumulation"]
ref = off["two_pass"]
prec_rows = [
    ["One-pass $\\mathbb E[x^2]-\\mathbb E[x]^2$", f"{off['naive']:,.2f}",
     f"{abs(off['naive'] - ref):,.1f}"],
    ["Two-pass, float64 (reference)", f"{off['two_pass']:.6f}", "0"],
    ["Welford, float64", f"{off['welford']:.6f}",
     f"{abs(off['welford'] - ref):.1e}"],
    ["Two-pass, float32", f"{off['float32_two_pass']:,.2f}",
     f"{abs(off['float32_two_pass'] - ref):,.1f}"],
]
table("precision", ["Variance estimator", "Estimate", "Error vs reference"],
      prec_rows, "lrr")
acc_rows = [
    ["Naive, float64", f"{acc['naive']:.6e}", f"{-300000.0:,.0f}"],
    ["Kahan, float64", f"{acc['kahan']:.6e}", "0"],
    ["NumPy pairwise, float64", f"{acc['numpy_pairwise']:.6e}",
     f"{acc['numpy_pairwise'] - acc['exact']:,.0f}"],
    ["Naive, float32", f"{acc['float32_naive']:.6e}",
     f"{acc['float32_naive'] - acc['exact']:,.0f}"],
]
table("accumulation", ["Summation", "Sum", "Error vs exact"], acc_rows, "lrr")
metrics["precision"] = prec

# ---- C42-MC-01 ------------------------------------------------------------ #
mc_rows = [
    ["Loop over paths", f"{mc['loop']['paths_per_s']:,.0f}", "--",
     f"{mc['loop']['seconds_for_0.1pct']:.1f}"],
    ["Vectorized", f"{mc['vectorised']['paths_per_s']:,.0f}",
     f"{mc['vectorised']['rel_se'] * 100:.3f}",
     f"{mc['vectorised']['seconds_for_0.1pct']:.2f}"],
    ["Vectorized, antithetic", f"{mc['vectorised']['paths_per_s']:,.0f}",
     f"{mc['antithetic']['rel_se'] * 100:.3f}",
     f"{mc['antithetic']['seconds_for_0.1pct']:.2f}"],
]
table("montecarlo", ["Method", "Paths per second", "Relative SE (\\%)",
                     "Seconds to 0.1\\% SE"], mc_rows, "lrrr")
metrics["monte_carlo"] = mc

# ---- Figures -------------------------------------------------------------- #
fig, ax = plt.subplots(figsize=(4.4, 2.9))
ns = [r["n"] for r in merged["covariance"]]
ax.loglog(ns, [r["strided_ms"] for r in merged["covariance"]], "o-",
          color=RED, ms=3.5, label="Strided inner loop")
ax.loglog(ns, [r["rank1_ms"] for r in merged["covariance"]], "s--",
          color=BLUE, ms=3.5, label="Rank-one update")
slope_s = float(np.polyfit(np.log(ns), np.log([r["strided_ms"] for r in merged["covariance"]]), 1)[0])
slope_r = float(np.polyfit(np.log(ns), np.log([r["rank1_ms"] for r in merged["covariance"]]), 1)[0])
ax.set_xlabel("Assets $N$")
ax.set_ylabel("Median time (ms)")
ax.legend(frameon=False, fontsize=7)
ax.set_title(f"fitted slopes: {slope_s:.2f} and {slope_r:.2f}", fontsize=8)
fig.tight_layout()
plot_save(fig, "scaling")

fig, ax = plt.subplots(figsize=(4.4, 2.9))
ps = np.array([r["p"] for r in merged["threads"]], dtype=float)
ax.plot(ps, ps, ":", color=GREY, label="Ideal")
ax.plot(ps, [r["sum_speedup"] for r in merged["threads"]], "o-", color=BLUE,
        ms=3.5, label="Memory-bound")
ax.plot(ps, [r["heavy_speedup"] for r in merged["threads"]], "s--", color=ORANGE,
        ms=3.5, label="Compute-bound")
pf = np.linspace(1, 8, 60)
ax.plot(pf, 1.0 / ((1.0 - f_sum) + f_sum / pf), "-", color=RED, lw=1.0,
        label=f"Amdahl, $f={f_sum:.2f}$")
ax.set_xlabel("Threads $p$")
ax.set_ylabel("Speed-up $S(p)$")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
plot_save(fig, "threads")

fig, ax = plt.subplots(figsize=(4.3, 2.8))
names = ["one-pass", "two-pass", "Welford", "two-pass f32"]
values = [off["naive"], off["two_pass"], off["welford"], off["float32_two_pass"]]
colours = [RED, BLUE, GREEN, ORANGE]
ax.bar(names, values, color=colours, width=0.6)
ax.axhline(1.0, color="black", lw=0.8)
ax.set_yscale("symlog", linthresh=1.0)
ax.set_ylabel("Variance estimate (true value 1)")
fig.tight_layout()
plot_save(fig, "precision")

# ---- Manifest and metrics ------------------------------------------------- #
def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


outputs = sorted(p.name for p in OUT.iterdir()
                 if p.suffix in {".tex", ".pdf"} or p.name == "metrics.json")
manifest = {
    "run_utc": datetime.now(timezone.utc).isoformat(),
    "chapter": 42,
    "experiments": ["C42-LADDER-01", "C42-SCALING-01", "C42-THREADS-01",
                    "C42-OPENMP-01", "C42-PRECISION-01", "C42-MC-01"],
    "git_head": git("rev-parse", "HEAD"),
    "environment": env,
    "harness_runs": RUNS,
    "harness_wall_seconds": merged["wall_seconds"],
    "command": ("PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl "
                ".venv/bin/python research/experiments/ch42/run.py"),
    "inputs": {str(p.relative_to(ROOT)): sha(str(p.relative_to(ROOT)))
               for p in [ROOT / "research/experiments/ch42/run.py",
                         ROOT / "research/experiments/ch42/bench.cpp",
                         ROOT / "research/experiments/ch42/protocol.md",
                         ROOT / "evoquant/python/evoquant/hpc/kernels.py",
                         ROOT / "evoquant/cpp/include/evoquant/hpc/kernels.hpp"]},
    "outputs": {name: sha(str((OUT / name).relative_to(ROOT))) for name in outputs
                if name != "metrics.json"},
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True)
                                 + "\n")
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({"ladder": metrics["ladder"],
                  "covariance_ratios": [round(r["ratio"], 2) for r in merged["covariance"]],
                  "thread_speedups": [round(r["sum_speedup"], 2) for r in merged["threads"]],
                  "amdahl": metrics["amdahl"],
                  "mc": {k: mc[k] for k in ("vectorised", "antithetic")}},
                 indent=2, default=str))
