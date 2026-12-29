#!/usr/bin/env python3
"""Standard-library analysis for the synthetic Chapter 41 experiment."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from evoquant.provenance import git

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/experiments/ch41"
DATA = OUT / "simulation.csv"
FAMILY = 9
FAMILY_ALPHA = 0.05
CONFIDENCE = 1.0 - FAMILY_ALPHA / FAMILY
N = 300


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def student_critical_approx(confidence: float, df: int) -> float:
    """Cornish-Fisher expansion through O(df^-2), for a two-sided interval."""
    z = statistics.NormalDist().inv_cdf((1.0 + confidence) / 2.0)
    return z + (z**3 + z) / (4.0 * df) + (5*z**5 + 16*z**3 + 3*z) / (96.0 * df**2)


TCRIT = student_critical_approx(CONFIDENCE, N - 1)


def mean_ci(values: list[float]) -> tuple[float, float, float]:
    mean = statistics.fmean(values)
    sem = statistics.stdev(values) / math.sqrt(len(values))
    return mean, mean - TCRIT * sem, mean + TCRIT * sem


def tex_picture(series: list[tuple[str, list[tuple[float, float, float, float]]]],
                path: Path, *, errorbars: bool, baseline: float | None = None,
                ylabel: str = "") -> None:
    width, height = 300, 150
    all_y = [v for _, points in series for p in points for v in (p[1], p[2], p[3])]
    if baseline is not None:
        all_y.append(baseline)
    ymin, ymax = min(all_y), max(all_y)
    span = max(ymax - ymin, 1e-10)
    ymin -= 0.10 * span
    ymax += 0.10 * span

    def xy(x: float, y: float) -> tuple[int, int]:
        return (int(28 + width * x / 20.0), int(18 + height * (y - ymin) / (ymax - ymin)))

    lines = [r"\setlength{\unitlength}{1pt}", r"\begin{picture}(360,205)",
             r"\put(28,18){\line(1,0){300}}", r"\put(28,18){\line(0,1){150}}"]
    for latency in (0, 5, 10, 15, 20):
        x, _ = xy(latency, ymin)
        lines += [rf"\put({x},15){{\makebox(0,0){{{latency}}}}}",
                  rf"\put({x},18){{\line(0,1){{3}}}}"]
    for name, points in series:
        coords = [xy(x, y) for x, y, _, _ in points]
        for (x1, y1), (x2, y2) in zip(coords, coords[1:]):
            lines.append(rf"\qbezier({x1},{y1})({x1},{y1})({x2},{y2})")
        for (lat, mean, low, high), (x, y) in zip(points, coords):
            if errorbars:
                _, yl = xy(lat, low)
                _, yh = xy(lat, high)
                lines.append(rf"\put({x},{yl}){{\line(0,1){{{max(1,yh-yl)}}}}}")
                lines.append(rf"\put({x-3},{yl}){{\line(1,0){{6}}}}")
                lines.append(rf"\put({x-3},{yh}){{\line(1,0){{6}}}}")
            lines.append(rf"\put({x},{y}){{\circle*{{4}}}}")
        lx, ly = xy(20, points[-1][1])
        lines.append(rf"\put({lx+8},{ly}){{\makebox(0,0)[l]{{{name}}}}}")
    if baseline is not None:
        _, y = xy(0, baseline)
        lines.append(rf"\put(28,{y}){{\line(1,0){{300}}}}")
    ytitle = ylabel.replace("&", r"\&")
    lines += [r"\put(180,0){\makebox(0,0){Latency (ms)}}",
              rf"\put(0,100){{\makebox(0,0)[l]{{{ytitle}}}}}", r"\end{picture}"]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    with DATA.open(newline="") as f:
        rows = list(csv.DictReader(f))
    expected = N * 3 * 3
    assert len(rows) == expected, f"expected {expected} rows, got {len(rows)}"
    keys = [(int(r["rep"]), float(r["latency_ms"]), float(r["depth"])) for r in rows]
    assert len(set(keys)) == expected
    by_condition: dict[tuple[float, float], list[dict[str, str]]] = {}
    for r in rows:
        by_condition.setdefault((float(r["latency_ms"]), float(r["depth"])), []).append(r)
        trades = int(r["trades"])
        gross, net, depth = float(r["gross_pnl"]), float(r["net_pnl"]), float(r["depth"])
        cost = 0.0001 + 2 * 0.00001 + 2 * 0.00002 / depth
        assert 0 <= trades <= 4000
        assert all(math.isfinite(float(r[k])) for k in ("gross_pnl", "net_pnl", "forecast_mse"))
        assert abs(gross - trades * cost - net) < 1e-8
        assert 0 <= float(r["directional_accuracy"]) <= 1

    summary = []
    for (latency, depth), data in sorted(by_condition.items()):
        col = lambda field: [float(r[field]) for r in data]
        mean, low, high = mean_ci(col("net_pnl"))
        summary.append({
            "latency_ms": latency, "depth": depth, "mean_net_pnl": mean,
            "ci_low": low, "ci_high": high,
            "mean_gross_pnl": statistics.fmean(col("gross_pnl")),
            "mean_trades": statistics.fmean(col("trades")),
            "mean_forecast_mse": statistics.fmean(col("forecast_mse")),
            "mean_zero_forecast_mse": statistics.fmean(col("zero_forecast_mse")),
            "mean_directional_accuracy": statistics.fmean(col("directional_accuracy")),
            "mean_directional_count": statistics.fmean(col("directional_count")),
            "ci_confidence_family_adjusted": CONFIDENCE,
        })

    outcsv = OUT / "summary.csv"
    with outcsv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    tex = [r"\begin{tabular}{rr rrrr}", r"\toprule",
           r"Latency (ms) & Depth & Net P\&L & Adjusted interval & Trades/path & Forecast MSE " + r"\\",
           r"\midrule"]
    for r in summary:
        tex.append(f"{r['latency_ms']:.0f} & {r['depth']:.0f} & {r['mean_net_pnl']:.5f} & "
                   f"[{r['ci_low']:.5f},{r['ci_high']:.5f}] & {r['mean_trades']:.1f} & "
                   f"{r['mean_forecast_mse']:.4f} " + r"\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "summary_table.tex").write_text("\n".join(tex) + "\n")

    depths = (1.0, 5.0, 20.0)
    pnl_series = []
    mse_series = []
    for depth in depths:
        subset = [r for r in summary if r["depth"] == depth]
        pnl_series.append((f"D={depth:g}", [(r["latency_ms"], r["mean_net_pnl"], r["ci_low"], r["ci_high"]) for r in subset]))
        mse_series.append((f"D={depth:g}", [(r["latency_ms"],
                          r["mean_forecast_mse"] / r["mean_zero_forecast_mse"], 0.0, 0.0) for r in subset]))
    tex_picture(pnl_series, OUT / "latency_depth_results.tex", errorbars=True, baseline=0.0,
                ylabel="Net P&L")
    tex_picture(mse_series, OUT / "forecast_error.tex", errorbars=False, baseline=1.0,
                ylabel="MSE ratio")

    try:
        git_head = git("rev-parse", "HEAD")
    except Exception:
        git_head = "unavailable"
    inputs = [OUT / "protocol.md", OUT / "analyze.py",
              ROOT / "evoquant/cpp/include/evoquant/order_flow/hawkes_simulator.hpp",
              ROOT / "evoquant/cpp/tests/simulate_order_flow.cpp",
              ROOT / "evoquant/python/evoquant/order_flow/hawkes.py"]
    outputs = [DATA, outcsv, OUT / "summary_table.tex", OUT / "latency_depth_results.tex", OUT / "forecast_error.tex"]
    manifest = {
        "run_utc": datetime.now(timezone.utc).isoformat(), "git_head": git_head,
        "python": platform.python_version(), "platform": platform.platform(),
        "cpp_compile": "c++ -std=c++20 -O2 -Wall -Wextra -pedantic -I evoquant/cpp/include evoquant/cpp/tests/simulate_order_flow.cpp -o /tmp/qie-ch41-simulator",
        "cpp_run": "/tmp/qie-ch41-simulator research/experiments/ch41/simulation.csv",
        "python_command": "PYTHONPATH=evoquant/python .venv/bin/python research/experiments/ch41/analyze.py",
        "replications": N, "conditions": FAMILY,
        "familywise_error_rate": FAMILY_ALPHA,
        "student_t_critical_approximation": TCRIT,
        "input_hashes": {str(p.relative_to(ROOT)): sha256(p) for p in inputs},
        "output_hashes": {str(p.relative_to(ROOT)): sha256(p) for p in outputs},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"analyzed {len(rows)} rows; {len(summary)} conditions; t_crit~{TCRIT:.4f}")


if __name__ == "__main__":
    main()
