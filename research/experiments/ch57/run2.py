"""C57-BASE-02 and C57-CONTEXT-03: LSTM/TCN baselines and context length.

Registered in ``manifest_base.json`` and ``manifest_context.json`` before
execution. The data-generating process, splits, scaling and training protocol are
imported unchanged from ``run.py`` so that every comparison is paired on the same
window.

    PYTHONPATH=research/experiments/ch57 .venv/bin/python \
      research/experiments/ch57/run2.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/qie-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "evoquant/python"))

import run as base                      # noqa: E402  (the C57-ATTN-01 protocol)
from evoquant.nn import LSTMForecaster, TCNForecaster, self_test   # noqa: E402

OUT = HERE
REPS = base.REPS
TRAIN, VAL = base.TRAIN, base.VAL
D = base.D

plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight"})
PURPLE, TEAL, GREY, ORANGE = "#69558d", "#6b9b8a", "#9ca3af", "#c98b4b"


def summary(a, crit=2.06866):
    a = np.asarray(a, float)
    se = a.std(ddof=1) / np.sqrt(len(a))
    m = a.mean()
    return {"mean": float(m), "sd": float(a.std(ddof=1)),
            "ci95": [float(m - crit * se), float(m + crit * se)]}


def write_table(stem, stats):
    (OUT / f"table_{stem}.tex").write_text(
        f"{stats['mean']:.4f} [{stats['ci95'][0]:.4f}, {stats['ci95'][1]:.4f}]\n")


def prepare(rep, length):
    """Everything a model needs for replication ``rep`` at context ``length``."""
    xraw, r, z, s = base.generate(570057 + rep)
    origins = np.arange(length - 1, base.N - 1)
    seq = np.stack([xraw[t - length + 1:t + 1] for t in origins])
    yraw = r[origins + 1]
    tr = origins < TRAIN
    va = (origins >= TRAIN) & (origins < TRAIN + VAL)
    te = origins >= TRAIN + VAL
    mu = xraw[:TRAIN].mean(0)
    sd = xraw[:TRAIN].std(0)
    sd[sd < 1e-8] = 1
    xseq = (seq - mu[None, None, :]) / sd[None, None, :]
    xflat = xseq.reshape(len(seq), -1)
    ym = yraw[tr].mean()
    ys = max(yraw[tr].std(), 1e-8)
    y = (yraw - ym) / ys
    fm = xflat[tr].mean(0)
    fs = xflat[tr].std(0)
    fs[fs < 1e-8] = 1
    xf = (xflat - fm) / fs
    ar = np.stack([[r[t - j + 1] for j in range(1, 6)] for t in origins])
    ar = (ar - ym) / ys
    return {"origins": origins, "xseq": xseq, "xf": xf, "y": y, "ar": ar,
            "tr": tr, "va": va, "te": te, "ym": ym, "ys": ys, "r": r}


def main():
    gcheck = self_test()
    print("gradient check:", gcheck)
    assert max(gcheck.values()) < 1e-6, gcheck

    archived = json.loads((OUT / "results.json").read_text())
    arch = {row["replication"]: row for row in archived["runs"]}

    pos = base.sinusoidal(base.L, D)
    rows = []
    for rep in range(REPS):
        p = prepare(rep, base.L)
        t0 = time.perf_counter()
        lstm = LSTMForecaster(p["xseq"].shape[2], hidden=8, weight_decay=1e-3,
                              seed=570057 + rep)
        lstm.fit(p["xseq"][p["tr"]], p["y"][p["tr"]],
                 p["xseq"][p["va"]], p["y"][p["va"]], seed=570057 + rep)
        lstm_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        tcn = TCNForecaster(p["xseq"].shape[2], hidden=8, weight_decay=1e-3,
                            seed=570057 + rep)
        tcn.fit(p["xseq"][p["tr"]], p["y"][p["tr"]],
                p["xseq"][p["va"]], p["y"][p["va"]], seed=570057 + rep)
        tcn_s = time.perf_counter() - t0
        yte = p["y"][p["te"]]
        row = {"replication": rep, "lstm_mse": float(np.mean((lstm.predict(p["xseq"][p["te"]]) - yte) ** 2)),
               "tcn_mse": float(np.mean((tcn.predict(p["xseq"][p["te"]]) - yte) ** 2)),
               "lstm_seconds": lstm_s, "tcn_seconds": tcn_s,
               "attention_mse": arch[rep]["attention_mse"],
               "ar5_mse": arch[rep]["ar5_mse"],
               "ridge_mse": arch[rep]["ridge_mse"],
               "boost_mse": arch[rep]["boost_mse"]}
        for name in ("lstm", "tcn"):
            row[f"{name}_minus_attention"] = row[f"{name}_mse"] - row["attention_mse"]
            row[f"{name}_minus_ar5"] = row[f"{name}_mse"] - row["ar5_mse"]
            row[f"{name}_minus_ridge"] = row[f"{name}_mse"] - row["ridge_mse"]
            row[f"{name}_minus_boost"] = row[f"{name}_mse"] - row["boost_mse"]
        rows.append(row)
        print(f"rep {rep}: lstm {row['lstm_mse']:.4f} ({lstm_s:.1f}s) "
              f"tcn {row['tcn_mse']:.4f} ({tcn_s:.1f}s) "
              f"attn {row['attention_mse']:.4f}")

    keys = (["attention_mse", "lstm_mse", "tcn_mse", "ar5_mse", "ridge_mse",
             "boost_mse"]
            + [f"{m}_minus_attention" for m in ("lstm", "tcn")]
            + [f"{m}_minus_{b}" for m in ("lstm", "tcn") for b in ("ar5", "ridge", "boost")])
    metrics = {k: summary([r[k] for r in rows]) for k in keys}
    metrics["lstm_seconds"] = summary([r["lstm_seconds"] for r in rows])
    metrics["tcn_seconds"] = summary([r["tcn_seconds"] for r in rows])
    (OUT / "results_base.json").write_text(json.dumps(
        {"experiment_id": "C57-BASE-02", "status": "executed",
         "replications": REPS, "gradient_check": gcheck,
         "metrics": metrics, "runs": rows}, indent=2) + "\n")
    for k in keys[1:5] + [f"{m}_minus_attention" for m in ("lstm", "tcn")] + \
            [f"{m}_minus_{b}" for m in ("lstm", "tcn") for b in ("ar5", "ridge", "boost")]:
        write_table(k.replace("_mse", "").replace("_minus_", "_"), metrics[k])

    # ---- figure: all seven models side by side -------------------------- #
    names = ["Zero", "AR(5)", "Ridge", "Boosting", "Attention", "LSTM", "TCN"]
    zero = summary([arch[r]["zero_mse"] for r in range(REPS)])
    ks = [zero, metrics["ar5_mse"], metrics["ridge_mse"], metrics["boost_mse"],
          metrics["attention_mse"], metrics["lstm_mse"], metrics["tcn_mse"]]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.bar(names, [m["mean"] for m in ks], yerr=[m["sd"] for m in ks], capsize=3,
           color=[GREY, "#7c94b8", "#95a8c7", "#83a99b", PURPLE, TEAL, ORANGE])
    ax.set(ylabel="Chronological test MSE (standardized)",
           title="C57-BASE-02: seven models on identical windows (24 replications)")
    ax.tick_params(axis="x", rotation=12)
    fig.tight_layout()
    fig.savefig(OUT / "baselines.pdf", metadata={"CreationDate": None})
    plt.close(fig)

    # ---- C57-CONTEXT-03 -------------------------------------------------- #
    C_REPS = 12
    ctx_rows = []
    for L in (4, 8, 16, 32):
        posL = base.sinusoidal(L, D)
        mses, diffs, secs, epochs = [], [], [], []
        for rep in range(C_REPS):
            p = prepare(rep, L)
            # ridge on the same flattened window, refitted per L
            models = [(np.mean((base.ridge(p["xf"][p["tr"]], p["y"][p["tr"]], lam)(p["xf"][p["va"]]) - p["y"][p["va"]]) ** 2), lam)
                      for lam in (.1, 1., 10.)]
            lam = min(models)[1]
            fr = base.ridge(p["xf"][p["tr"]], p["y"][p["tr"]], lam)
            ridge_mse = float(np.mean((fr(p["xf"][p["te"]]) - p["y"][p["te"]]) ** 2))
            t0 = time.perf_counter()
            q, curve = base.train_attention(p["xseq"][p["tr"]], p["y"][p["tr"]],
                                            p["xseq"][p["va"]], p["y"][p["va"]],
                                            570157 + rep, posL)
            secs.append(time.perf_counter() - t0)
            epochs.append(len(curve))
            att = float(np.mean((base.attention_forward(p["xseq"][p["te"]], q, posL) - p["y"][p["te"]]) ** 2))
            mses.append(att)
            diffs.append(att - ridge_mse)
        ctx_rows.append({"context": L, "attention_mse": summary(mses, 2.20099),
                         "attention_minus_ridge": summary(diffs, 2.20099),
                         "seconds": summary(secs, 2.20099),
                         "epochs": summary(epochs, 2.20099)})
        print(f"L={L}: attn {np.mean(mses):.4f} ridge diff {np.mean(diffs):+.4f} "
              f"{np.mean(secs):.1f}s")
    (OUT / "results_context.json").write_text(json.dumps(
        {"experiment_id": "C57-CONTEXT-03", "status": "executed",
         "replications": C_REPS, "rows": ctx_rows}, indent=2) + "\n")

    txt = ["\\begin{tabular}{rrrrr}\\toprule",
           "Context $L$ & Attention MSE & Attention $-$ ridge & Train (s) & Epochs\\\\",
           "\\midrule"]
    for row in ctx_rows:
        txt.append(f"{row['context']} & {row['attention_mse']['mean']:.4f} & "
                   f"{row['attention_minus_ridge']['mean']:+.4f} & "
                   f"{row['seconds']['mean']:.2f} & {row['epochs']['mean']:.1f}\\\\")
    txt += ["\\bottomrule", "\\end{tabular}", ""]
    (OUT / "table_context.tex").write_text("\n".join(txt))

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9))
    Ls = [r["context"] for r in ctx_rows]
    axes[0].plot(Ls, [r["attention_mse"]["mean"] for r in ctx_rows], "o-", color=PURPLE,
                 label="Attention")
    axes[0].axhline(metrics["ar5_mse"]["mean"], ls="--", color=GREY, label="AR(5)")
    axes[0].set(xlabel="Context length $L$", ylabel="Test MSE", xscale="log", xticks=Ls,
                xticklabels=[str(v) for v in Ls])
    axes[0].legend(frameon=False, fontsize=7)
    axes[1].plot(Ls, [r["seconds"]["mean"] for r in ctx_rows], "s-", color=TEAL)
    axes[1].set(xlabel="Context length $L$", ylabel="Training seconds per fit",
                xscale="log", xticks=Ls, xticklabels=[str(v) for v in Ls])
    fig.tight_layout()
    fig.savefig(OUT / "context.pdf", metadata={"CreationDate": None})
    plt.close(fig)

    print(json.dumps({k: round(v["mean"], 4) for k, v in metrics.items()
                      if k.endswith("_mse")}, indent=1))


if __name__ == "__main__":
    main()
