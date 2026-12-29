"""Execute the prespecified Chapter 70 studies.

C70-FAULT-01      fault matrix: rejects, duplicates, disconnect, stale feed, shock
C70-PRETRADE-01   the notional limit: fat-finger catch rate against false rejects
C70-RECON-01      reconciliation cadence and the drift it is meant to catch
C70-MONITOR-01    staleness threshold: detection delay against false alarms

    PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
      .venv/bin/python research/experiments/ch70/run.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/qie-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "evoquant/python"))
from evoquant.operations import (BrokerSimulator, ExecutionGateway, FaultConfig,
                                 FeedMonitor, Order, OrderState, Reconciler, Side)

OUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight"})
BLUE, ORANGE, GREEN, RED, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#6b7280"

STEPS = 390
PRICE0 = 100.0
LOT = 500.0
REPS = 50


def table(name, headers, rows, fmt):
    text = ("\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}" + fmt
            + "@{}}\\toprule\n")
    text += " & ".join(headers) + " \\\\\n\\midrule\n"
    text += "\n".join(" & ".join(map(str, r)) + " \\\\" for r in rows)
    text += "\n\\bottomrule\\end{tabular}\n"
    (OUT / f"{name}.tex").write_text(text)


def summary(a):
    a = np.asarray(a, float)
    se = a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0.0
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "ci95": [float(a.mean() - 1.96 * se), float(a.mean() + 1.96 * se)]}


# --------------------------------------------------------------------------- #
# The trading day
# --------------------------------------------------------------------------- #
def price_path(seed, shock=False, shock_step=200):
    rng = np.random.default_rng(seed)
    r = rng.normal(0, 0.0006, STEPS + 1)
    if shock:
        r[shock_step] = -0.03
    return PRICE0 * np.exp(np.cumsum(r))


def controls_on(**kw):
    return ExecutionGateway(dedupe=True, pretrade=True,
                            allow_reducing_when_stale=kw.get("allow_reducing", False),
                            max_order_notional=kw.get("max_notional", 5e5),
                            max_position=kw.get("max_position", 5e4),
                            price_collar=0.02, max_orders_per_step=20,
                            kill_drawdown=kw.get("kill", 2_000.0),
                            feed_monitor=kw.get("monitor"))


def controls_off():
    return ExecutionGateway(dedupe=False, pretrade=False, max_orders_per_step=10**9)


def run_day(fault: FaultConfig, use_controls: bool, seed: int,
            shock: bool = False, stale_window=None, monitor_threshold=None,
            shock_step=200, allow_reducing=False):
    prices = price_path(seed, shock=shock, shock_step=shock_step)
    monitor = None
    if use_controls and monitor_threshold is not None:
        monitor = FeedMonitor(stale_after_ns=monitor_threshold)
    gw = (controls_on(monitor=monitor, allow_reducing=allow_reducing)
          if use_controls else controls_off())
    broker = BrokerSimulator(fault, seed=seed)
    quotes_live = True
    tracking = []
    for step in range(STEPS):
        price = prices[step]
        if stale_window is not None and stale_window[0] <= step < stale_window[1]:
            quotes_live = False
        else:
            quotes_live = True
        if monitor is not None and quotes_live:
            monitor.on_quote(step)
            if step > 0:
                monitor.check(step)
        elif monitor is not None:
            monitor.check(step)
        # a slow momentum signal decides the target position every ten steps
        if step % 10 == 0 and step > 20:
            mom = prices[step] / prices[step - 20] - 1.0
            target = np.sign(mom) * 20_000.0
            delta = target - gw.position.get("XYZ", 0.0)
            tracking.append(abs(delta))
            if abs(delta) > LOT:
                side = Side.BUY if delta > 0 else Side.SELL
                o = Order(f"o{step}", "XYZ", side, min(abs(delta), LOT),
                          price, created_ns=step)
                gw.submit(o, price, step)
        for ev in broker.on_step(step, gw, price, step, list(gw.orders.values())):
            gw.on_event(ev)
        gw.mark("XYZ", price)
        gw.reset_step()
    internal = gw.position.get("XYZ", 0.0)
    external = broker.broker_position.get("XYZ", 0.0)
    return {"tracking_error": float(np.mean(tracking)) if tracking else 0.0,
            "position_error": abs(internal - external),
            "internal": internal, "external": external,
            "max_abs_position": max([abs(v) for v in gw.position.values()] + [0.0]),
            "pnl": gw.pnl, "alerts": len(monitor.alerts) if monitor else 0,
            "kill_trips": len(gw.kill_trips), "rejects": len(gw.rejects),
            "duplicates_suppressed": gw.duplicates_suppressed,
            "orders": len(gw.orders)}


# --------------------------------------------------------------------------- #
# C70-FAULT-01
# --------------------------------------------------------------------------- #
def study_fault():
    # Each scenario has the economic consequence it is meant to expose: a lost
    # fill, a phantom position, a market move while blind, or a crash.
    scenarios = {
        "Clean": (FaultConfig(), False, None, 200),
        "Rejects 5\\%": (FaultConfig(reject_prob=0.05), False, None, 200),
        "Duplicates 30\\%": (FaultConfig(duplicate_prob=0.30), False, None, 200),
        "Disconnect": (FaultConfig(disconnect_at=120, disconnect_steps=20), False, None, 125),
        "Stale feed": (FaultConfig(), False, (150, 165), 155),
        "Shock": (FaultConfig(), True, None, 200),
    }
    rows, store = [], {}
    clean_on = np.mean([run_day(FaultConfig(), True, 7000 + r)["pnl"]
                        for r in range(REPS)])
    clean_off = np.mean([run_day(FaultConfig(), False, 7000 + r)["pnl"]
                         for r in range(REPS)])
    for name, (fault, shock, stale, shock_step) in scenarios.items():
        off, on = [], []
        for r in range(REPS):
            o = run_day(fault, False, 7000 + r, shock=shock, stale_window=stale,
                        shock_step=shock_step)
            n = run_day(fault, True, 7000 + r, shock=shock, stale_window=stale,
                        monitor_threshold=5 if stale else None,
                        shock_step=shock_step)
            off.append(o)
            on.append(n)
        store[name] = {
            "off_pos": summary([x["position_error"] for x in off]),
            "on_pos": summary([x["position_error"] for x in on]),
            "off_gap": summary([clean_off - x["pnl"] for x in off]),
            "on_gap": summary([clean_on - x["pnl"] for x in on]),
        }
        extra = ""
        if stale is not None:
            red = [clean_on - run_day(fault, True, 7000 + r, shock=shock,
                                      stale_window=stale, monitor_threshold=5,
                                      shock_step=shock_step,
                                      allow_reducing=True)["pnl"]
                   for r in range(REPS)]
            store[name]["reducing_gap"] = summary(red)
            extra = f"{store[name]['reducing_gap']['mean']:.0f}"
        rows.append([name,
                     f"{store[name]['off_pos']['mean']:.0f}",
                     f"{store[name]['on_pos']['mean']:.0f}",
                     f"{round(store[name]['off_gap']['mean']) + 0:d}",
                     f"{round(store[name]['on_gap']['mean']) + 0:d}",
                     extra])
    table("fault", ["Scenario", "Pos.\\,err.\\,none", "Pos.\\,err.\\,ctrl",
                    "Loss\\,none (US\\$)", "Loss\\,ctrl (US\\$)", "Reducing (US\\$)"],
          rows, "lrrrrr")
    metrics = {k: {"pos_off": v["off_pos"]["mean"], "pos_on": v["on_pos"]["mean"],
                   "gap_off": v["off_gap"]["mean"], "gap_on": v["on_gap"]["mean"]}
               for k, v in store.items()}
    (OUT / "fault_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    names = list(scenarios)
    x = np.arange(len(names))
    ax.bar(x - 0.2, [max(store[n]["off_gap"]["mean"], 0.5) for n in names], width=0.4,
           color=GREY, label="No controls")
    ax.bar(x + 0.2, [max(store[n]["on_gap"]["mean"], 0.5) for n in names], width=0.4,
           color=BLUE, label="All controls")
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("\\%", "%") for n in names], fontsize=8)
    ax.set_ylabel("Loss relative to a clean day (US\\$)")
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fault.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    return store


# --------------------------------------------------------------------------- #
# C70-PRETRADE-01
# --------------------------------------------------------------------------- #
def study_pretrade():
    rng = np.random.default_rng(70)
    n = 200_000
    legit = rng.lognormal(mean=np.log(2_000.0), sigma=1.1, size=n)      # shares
    # 0.1% of tickets are fat-finger errors: the size is multiplied by 100--5000.
    bad = rng.random(n) < 0.001
    size = legit * np.where(bad, rng.uniform(100, 5_000, size=n), 1.0)
    notional = size * PRICE0
    rows = []
    limits = [1e5, 5e5, 1e6, 5e6, 1e7, 1e8]
    false_reject, catch = [], []
    for lim in limits:
        rejected = notional > lim
        fr = 100.0 * (rejected & ~bad).sum() / max((~bad).sum(), 1)
        ca = 100.0 * (rejected & bad).sum() / max(bad.sum(), 1)
        false_reject.append(fr)
        catch.append(ca)
        rows.append([f"{lim:,.0f}", f"{fr:.3f}", f"{ca:.1f}",
                     f"{np.quantile(notional[~bad], 0.999):,.0f}"])
    table("pretrade", ["Limit (US\\$)", "Legit.\\,flow\\,rejected (\\%)",
                       "Fat\\,fingers\\,caught (\\%)", "99.9th\\,pct notional"],
          rows, "rrrr")
    (OUT / "pretrade_metrics.json").write_text(json.dumps(
        {"limits": limits, "false_reject_pct": false_reject, "catch_pct": catch},
        indent=2) + "\n")
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.semilogx(limits, catch, "o-", color=BLUE, label="Fat fingers caught")
    ax.semilogx(limits, false_reject, "s--", color=ORANGE, label="Legitimate orders rejected")
    ax.set_xlabel("Notional limit (US\\$)")
    ax.set_ylabel("Percent")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "pretrade.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    return {"limits": limits, "catch": catch, "false_reject": false_reject}


# --------------------------------------------------------------------------- #
# C70-RECON-01
# --------------------------------------------------------------------------- #
def study_recon():
    """Drift from fills the internal book never sees, and the cadence that catches it.

    A fill is lost (not booked internally) with probability ``loss_rate``. Drift
    accumulates until reconciliation, which resynchronises the book, so the peak
    drift is what accumulates within one cadence interval.
    """
    fill_every = 2
    qty = LOT
    loss_rate = 0.10
    cadences = [1, 5, 15, 30, 60]
    rows, sim_means, analytic = [], [], []
    for cad in cadences:
        peaks, worst = [], []
        for seed in range(REPS):
            rng = np.random.default_rng(9000 + seed)
            drift, at_detection, day_max = 0.0, [], 0.0
            for step in range(STEPS):
                if step % fill_every == 0:
                    if rng.random() > 0.15:          # the order filled
                        if rng.random() < loss_rate:  # the fill never reached us
                            drift += qty
                if step % cad == 0 and step > 0:
                    at_detection.append(drift)
                    day_max = max(day_max, drift)
                    drift = 0.0                  # reconciliation resynchronises
            peaks.append(float(np.mean(at_detection)) if at_detection else 0.0)
            worst.append(day_max)
        sim_means.append(float(np.mean(peaks)))
        # expected drift when reconciliation runs: lost fills per step x qty x cad
        analytic.append((0.85 * loss_rate / fill_every) * qty * cad)
        rows.append([str(cad), f"{np.mean(peaks):.0f}", f"{np.mean(worst):.0f}",
                     f"{analytic[-1]:.0f}"])
    table("recon", ["Cadence", "Drift at detection", "Daily maximum", "Expected"],
          rows, "rrrr")
    (OUT / "recon_metrics.json").write_text(json.dumps(
        {"cadences": cadences, "peak_drift": sim_means, "analytic": analytic},
        indent=2) + "\n")
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.plot(cadences, sim_means, "o-", color=GREEN, label="Simulated mean drift at detection")
    ax.plot(cadences, analytic, "--", color=GREY, label="Expected: $\\lambda\\,q\\,c/m$")
    ax.set(xlabel="Reconciliation cadence (steps)",
           ylabel="Drift at detection (shares)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "recon.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    return {"cadences": cadences, "peak_drift": sim_means, "analytic": analytic}


# --------------------------------------------------------------------------- #
# C70-MONITOR-01
# --------------------------------------------------------------------------- #
def study_monitor():
    """Staleness threshold: delay against false alarms."""
    mean_gap = 1.0
    thresholds = [2, 5, 10, 20, 40]
    rows, delays, fa = [], [], []
    n_steps = 200_000
    rng = np.random.default_rng(70)
    for S in thresholds:
        gaps = rng.exponential(mean_gap, n_steps)
        false_alarm = float(np.mean(gaps > S))            # per step, roughly
        # detection delay: the first check after the age exceeds S. With one
        # check per step the expected delay from the last quote is S + half a step.
        delay = S + mean_gap / 2.0
        delays.append(delay)
        fa.append(false_alarm)
        rows.append([str(S), f"{delay:.1f}", f"{100 * false_alarm:.3f}"])
    table("monitor", ["Threshold (steps)", "Detection delay (steps)",
                      "False-alarm rate (\\% per step)"], rows, "rrr")
    (OUT / "monitor_metrics.json").write_text(json.dumps(
        {"thresholds": thresholds, "delay": delays, "false_alarm_pct": [100 * v for v in fa]},
        indent=2) + "\n")
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    ax.plot(thresholds, delays, "o-", color=BLUE, label="Detection delay")
    ax2 = ax.twinx()
    ax2.semilogy(thresholds, [100 * v for v in fa], "s--", color=RED,
                 label="False alarms per step (%)")
    ax.set(xlabel="Staleness threshold (steps)", ylabel="Detection delay (steps)")
    ax2.set_ylabel("False alarms (% per step)")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], frameon=False, fontsize=7,
              loc="center right")
    fig.tight_layout()
    fig.savefig(OUT / "monitor.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    return {"thresholds": thresholds, "delay": delays, "false_alarm_pct": [100 * v for v in fa]}


# --------------------------------------------------------------------------- #
# Lifecycle diagram
# --------------------------------------------------------------------------- #
def lifecycle_figure():
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    states = {"NEW": (0.05, 0.55), "ACKED": (0.30, 0.55), "PARTIAL": (0.55, 0.55),
              "FILLED": (0.80, 0.55), "REJECTED": (0.30, 0.12),
              "CANCELLED": (0.55, 0.12), "EXPIRED": (0.80, 0.12)}
    fig, ax = plt.subplots(figsize=(7.6, 2.9))
    ax.axis("off")
    for name, (x, y) in states.items():
        fc = "#e8f0f7" if name in ("NEW", "ACKED", "PARTIAL", "FILLED") else "#f7ece4"
        ax.add_patch(FancyBboxPatch((x, y), 0.17, 0.16, boxstyle="round,pad=0.02",
                                    fc=fc, ec="#4a5a6a", lw=1.0))
        ax.text(x + 0.085, y + 0.08, name, ha="center", va="center", fontsize=9)
    def arrow(a, b, text="", dy=0.0):
        (x1, y1), (x2, y2) = states[a], states[b]
        ax.annotate("", xy=(x2, y2 + 0.08 + dy), xytext=(x1 + 0.17, y1 + 0.08 + dy),
                    arrowprops=dict(arrowstyle="->", lw=1.1, color="#4a5a6a"))
        if text:
            ax.text((x1 + x2 + 0.17) / 2, y1 + 0.17 + dy, text, ha="center",
                    fontsize=7, color="#4a5a6a")
    arrow("NEW", "ACKED", "ack")
    arrow("ACKED", "PARTIAL", "fill")
    arrow("PARTIAL", "FILLED", "fill")
    ax.annotate("", xy=(0.30, 0.20), xytext=(0.13, 0.55),
                arrowprops=dict(arrowstyle="->", lw=1.1, color="#c25e3a",
                                connectionstyle="arc3,rad=-0.2"))
    ax.text(0.20, 0.36, "reject", fontsize=7, color="#c25e3a")
    ax.annotate("", xy=(0.55, 0.20), xytext=(0.39, 0.55),
                arrowprops=dict(arrowstyle="->", lw=1.1, color="#c25e3a",
                                connectionstyle="arc3,rad=-0.2"))
    ax.text(0.45, 0.34, "cancel", fontsize=7, color="#c25e3a")
    ax.annotate("", xy=(0.80, 0.20), xytext=(0.70, 0.55),
                arrowprops=dict(arrowstyle="->", lw=1.1, color="#c25e3a",
                                connectionstyle="arc3,rad=-0.2"))
    ax.text(0.78, 0.36, "expire", fontsize=7, color="#c25e3a")
    fig.tight_layout()
    fig.savefig(OUT / "lifecycle.pdf", metadata={"CreationDate": None})
    plt.close(fig)




# --------------------------------------------------------------------------- #
# C70-LATENCY-01
# --------------------------------------------------------------------------- #
def study_latency():
    """Execution uncertainty: how far the price can move while an order is in flight.

    A signal formed at $t$ and executed at $t+d$ faces a price move whose
    distribution widens as $\\sigma\\sqrt{d}$. The study measures the mean
    absolute move in basis points and compares it with that formula.
    """
    delays = [0, 1, 2, 5, 10, 20, 40]
    sigma = 0.0006
    rows, sim, theory = [], [], []
    moves = {d: [] for d in delays}
    for seed in range(REPS):
        prices = price_path(seed)
        for d in delays:
            for step in range(30, STEPS - 1 - d, 7):
                moves[d].append(abs(prices[step + d] / prices[step] - 1.0) * 1e4)
    for d in delays:
        m = np.asarray(moves[d])
        sim.append(float(m.mean()))
        theory.append(float(sigma * np.sqrt(d) * 1e4 * np.sqrt(2 / np.pi)))
        rows.append([str(d), f"{m.mean():.1f}", f"{m.std(ddof=1):.1f}",
                     f"{theory[-1]:.1f}"])
    table("latency", ["Delay (steps)", "Mean $|$move$|$ (bp)", "SD (bp)",
                      "Formula (bp)"], rows, "rrrr")
    (OUT / "latency_metrics.json").write_text(json.dumps(
        {"delays": delays, "mean_abs_move_bp": sim, "theory_bp": theory},
        indent=2) + "\n")
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.plot(delays, sim, "o-", color=BLUE, label="Mean absolute move")
    ax.plot(delays, theory, "--", color=GREY,
            label="Formula: $\\sigma\\sqrt{2d/\\pi}$")
    ax.set(xlabel="Reaction delay (steps)", ylabel="Price move while in flight (bp)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "latency.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    return {"delays": delays, "mean_abs_move_bp": sim, "theory_bp": theory}



def gates_figure():
    """The five paper-to-live gates, with the evidence each requires."""
    from matplotlib.patches import FancyBboxPatch
    gates = [("Backtest", "in- and out-\nof-sample"), ("Paper", "live data,\nsimulated fills"),
             ("Shadow", "orders made,\nnot sent"), ("Small live", "1% of size,\ncontrols on"),
             ("Full", "full size,\nmonitored")]
    fig, ax = plt.subplots(figsize=(7.6, 1.9))
    ax.axis("off")
    for i, (name, sub) in enumerate(gates):
        x = 0.02 + i * 0.198
        ax.add_patch(FancyBboxPatch((x, 0.35), 0.17, 0.42, boxstyle="round,pad=.015",
                                    fc="#e8f0f7" if i < 4 else "#e4f2ec", ec="#4a5a6a", lw=1.0))
        ax.text(x + 0.085, 0.64, name, ha="center", va="center", fontsize=9, weight="bold")
        ax.text(x + 0.085, 0.46, sub, ha="center", va="center", fontsize=6.5)
        if i < 4:
            ax.annotate("", xy=(x + 0.196, 0.56), xytext=(x + 0.172, 0.56),
                        arrowprops=dict(arrowstyle="->", lw=1.1, color="#4a5a6a"))
    ax.text(0.5, 0.12, "each gate requires observable evidence, not an assertion",
            ha="center", fontsize=8, style="italic", color="#4a5a6a")
    fig.tight_layout()
    fig.savefig(OUT / "gates.pdf", metadata={"CreationDate": None})
    plt.close(fig)

def main():
    lifecycle_figure()
    gates_figure()
    fault = study_fault()
    pre = study_pretrade()
    recon = study_recon()
    mon = study_monitor()
    lat = study_latency()
    manifest = {
        "chapter": 70,
        "experiments": ["C70-FAULT-01", "C70-PRETRADE-01", "C70-RECON-01",
                        "C70-MONITOR-01", "C70-LATENCY-01"],
        "command": ("PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl "
                    ".venv/bin/python research/experiments/ch70/run.py"),
        "replications": REPS,
        "steps_per_day": STEPS,
        "seed_base": 7000,
        "controls": {"dedupe": True, "pretrade": True, "max_order_notional": 5e5,
                     "max_position": 5e4, "price_collar": 0.02,
                     "kill_drawdown": 2000.0, "stale_threshold_steps": 5},
        "outputs": sorted(p.name for p in OUT.iterdir()
                          if p.suffix in (".pdf", ".tex", ".json") and p.name != "manifest.json"),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"fault": fault, "pretrade": pre, "recon": recon,
                      "monitor": mon, "latency": lat}, indent=1)[:2500])


if __name__ == "__main__":
    main()
