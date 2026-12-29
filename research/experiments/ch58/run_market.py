"""Exploratory asset-graph feature ablation on cached monthly equity prices."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SNAPSHOT = ROOT / "datasets/raw/market-pilot-20261212T162009Z"
OUT = Path(__file__).resolve().parent / "market"
FILES = {"SPY": "01", "GOOG": "04", "GOOGL": "05", "XOM": "06", "CVX": "07", "WMT": "08", "TGT": "09", "JPM": "10", "BAC": "11"}
ASSETS = ["GOOG", "GOOGL", "XOM", "CVX", "WMT", "TGT", "JPM", "BAC"]
STRUCTURAL_PAIRS = [("GOOG", "GOOGL"), ("XOM", "CVX"), ("WMT", "TGT"), ("JPM", "BAC")]
REWIRED_PAIRS = [("GOOG", "XOM"), ("GOOGL", "CVX"), ("WMT", "JPM"), ("TGT", "BAC")]
TRAIN_END = pd.Timestamp("2013-12-31")
VAL_START = pd.Timestamp("2014-01-31")
VAL_END = pd.Timestamp("2017-12-31")
TEST_START = pd.Timestamp("2018-01-31")
PENALTIES = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


def load_close(symbol: str, file_id: str) -> pd.Series:
    path = SNAPSHOT / f"{file_id}_yahoo_finance_yfinance_{symbol}.json"
    bars = json.loads(path.read_text())["payload"]["bars"]
    frame = pd.DataFrame(bars)
    index = pd.to_datetime(frame["t"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    values = pd.to_numeric(frame["Adj Close"], errors="coerce").to_numpy()
    result = pd.Series(values, index=index, name=symbol).dropna()
    return result[~result.index.duplicated(keep="last")].sort_index()


def ridge_fit(x, y, penalty):
    design = np.column_stack([np.ones(len(x)), x])
    regularizer = np.eye(design.shape[1]) * penalty
    regularizer[0, 0] = 0
    return np.linalg.solve(design.T @ design / len(y) + regularizer, design.T @ y / len(y))


def ridge_predict(x, coef):
    return np.column_stack([np.ones(len(x)), x]) @ coef


def mse(y, pred):
    return float(np.mean((y - pred) ** 2))


def pair_map(pairs):
    result = {}
    for left, right in pairs:
        result[left] = right
        result[right] = left
    return result


def build_panel():
    daily = {symbol: load_close(symbol, file_id) for symbol, file_id in FILES.items()}
    prices = pd.concat({s: daily[s] for s in ASSETS}, axis=1, join="inner").dropna()
    spy = daily["SPY"].reindex(prices.index).ffill()
    monthly = prices.resample("ME").last().dropna()
    spy_monthly = spy.resample("ME").last().reindex(monthly.index).ffill()
    log_price = np.log(monthly)
    log_return = log_price.diff()
    spy_log = np.log(spy_monthly)
    spy_return = spy_log.diff()
    own = {}
    for asset in ASSETS:
        own[asset] = {
            "mom1": log_price[asset].diff(1),
            "mom3": log_price[asset].diff(3),
            "mom6": log_price[asset].diff(6),
            "mom12": log_price[asset].diff(12),
            "vol3": log_return[asset].rolling(3).std(),
        }
    target = log_return.shift(-1)
    structural, rewired = pair_map(STRUCTURAL_PAIRS), pair_map(REWIRED_PAIRS)
    rows = []
    for date in monthly.index:
        for asset in ASSETS:
            row = {"date": date, "asset": asset, "target": target.loc[date, asset]}
            for key, series in own[asset].items():
                row[f"own_{key}"] = series.loc[date]
            row["market_mom3"] = spy_log.diff(3).loc[date]
            row["market_vol3"] = spy_return.rolling(3).std().loc[date]
            for prefix, mapping in (("graph", structural), ("rewired", rewired)):
                peer = mapping[asset]
                for key, series in own[peer].items():
                    row[f"{prefix}_{key}"] = series.loc[date]
            rows.append(row)
    panel = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    return panel, prices


def fit_compare(panel, train, valid, test, own_cols, graph_cols, rewired_cols):
    xcols = {"Pooled own-feature ridge": own_cols,
             "Structural-graph ridge": own_cols + graph_cols,
             "Rewired-graph ridge": own_cols + rewired_cols}
    y = panel["target"].to_numpy(float)
    y_mean = float(y[train].mean())
    y_scale = max(float(y[train].std(ddof=1)), 1e-10)
    ys = (y - y_mean) / y_scale
    val_base = np.zeros(valid.sum())
    chosen = {}
    val_results = {"Training-mean baseline": mse(ys[valid], val_base)}
    for name, cols in xcols.items():
        raw = panel[cols].to_numpy(float)
        mean = raw[train].mean(axis=0)
        scale = raw[train].std(axis=0, ddof=1)
        scale = np.where(scale < 1e-10, 1, scale)
        x = (raw - mean) / scale
        candidates = []
        for penalty in PENALTIES:
            coef = ridge_fit(x[train], ys[train], penalty)
            candidates.append((mse(ys[valid], ridge_predict(x[valid], coef)), penalty))
        val_mse, penalty = min(candidates, key=lambda a: a[0])
        chosen[name] = penalty
        val_results[name] = val_mse
        # Refit transforms and coefficients on train+validation only.
        fit = train | valid
        mean_final = raw[fit].mean(axis=0)
        scale_final = raw[fit].std(axis=0, ddof=1)
        scale_final = np.where(scale_final < 1e-10, 1, scale_final)
        x_final = (raw - mean_final) / scale_final
        y_mean_final = float(y[fit].mean())
        y_scale_final = max(float(y[fit].std(ddof=1)), 1e-10)
        y_final = (y - y_mean_final) / y_scale_final
        coef_final = ridge_fit(x_final[fit], y_final[fit], penalty)
        pred = ridge_predict(x_final[test], coef_final)
        if name == "Pooled own-feature ridge":
            own_pred = pred
        elif name == "Structural-graph ridge":
            graph_pred = pred
        else:
            rewired_pred = pred
        chosen[name] = {"penalty": penalty, "validation_mse_standardized": val_mse}
    fit = train | valid
    yf_mean = float(y[fit].mean())
    yf_scale = max(float(y[fit].std(ddof=1)), 1e-10)
    y_test = (y[test] - yf_mean) / yf_scale
    baseline = np.zeros(test.sum())
    predictions = {"Training-mean baseline": baseline,
                   "Pooled own-feature ridge": own_pred,
                   "Structural-graph ridge": graph_pred,
                   "Rewired-graph ridge": rewired_pred}
    base_mse = mse(y_test, baseline)
    results = {}
    for name, pred in predictions.items():
        err = mse(y_test, pred)
        results[name] = {"mse_standardized": err, "mse_ratio_to_mean": err / base_mse,
                         "r2": float(1 - np.sum((y_test - pred) ** 2) / np.sum((y_test - y_test.mean()) ** 2))}
    return val_results, chosen, results, predictions, y_test


def mean_monthly_rank_ic(panel_test, pred):
    frame = panel_test[["date", "target"]].copy()
    frame["prediction"] = pred
    values = []
    for _, group in frame.groupby("date"):
        a = group["target"].rank(method="average").to_numpy()
        b = group["prediction"].rank(method="average").to_numpy()
        if np.std(a) > 0 and np.std(b) > 0:
            values.append(float(np.corrcoef(a, b)[0, 1]))
    return float(np.mean(values)) if values else None


def main():
    panel, prices = build_panel()
    dates = panel["date"]
    train = (dates <= TRAIN_END).to_numpy()
    valid = ((dates >= VAL_START) & (dates <= VAL_END)).to_numpy()
    test = (dates >= TEST_START).to_numpy()
    own_cols = [f"own_{x}" for x in ("mom1", "mom3", "mom6", "mom12", "vol3")] + ["market_mom3", "market_vol3"]
    graph_cols = [f"graph_{x}" for x in ("mom1", "mom3", "mom6", "mom12", "vol3")]
    rewired_cols = [f"rewired_{x}" for x in ("mom1", "mom3", "mom6", "mom12", "vol3")]
    validation, selected, results, predictions, y_test = fit_compare(panel, train, valid, test, own_cols, graph_cols, rewired_cols)
    test_panel = panel.loc[test].reset_index(drop=True)
    rank_ic = {name: mean_monthly_rank_ic(test_panel, pred) for name, pred in predictions.items() if "baseline" not in name}
    output = {
        "experiment_id": "C58-MKT-GRAPH-01",
        "status": "exploratory_chronological_market_data_graph_feature_ablation",
        "source": "Cached Yahoo Finance daily adjusted-close bars sampled monthly",
        "snapshot_id": "market-pilot-20261212T162009Z",
        "assets": ASSETS,
        "market_context": "SPY",
        "graph_edges": {"structural_pairs": STRUCTURAL_PAIRS, "rewired_degree_preserving_pairs": REWIRED_PAIRS},
        "graph_definition": "Undirected degree-one graph; each node receives the contemporaneous feature vector of its paired neighbor.",
        "universe_rule": "Eight current surviving US equities; graph edges are predeclared issuer/sector relationships, not point-in-time relation histories.",
        "daily_common_start": str(prices.index[0].date()),
        "daily_common_end": str(prices.index[-1].date()),
        "target": "next-month adjusted-close log return",
        "own_features": own_cols,
        "graph_features": graph_cols,
        "splits": {"train_origin_end": str(TRAIN_END.date()), "validation_start": str(VAL_START.date()), "validation_end": str(VAL_END.date()), "holdout_start": str(TEST_START.date()), "holdout_end": str(test_panel.date.max().date()), "train_rows": int(train.sum()), "validation_rows": int(valid.sum()), "holdout_rows": int(test.sum())},
        "model_protocol": {"models": list(results), "model": "pooled ridge; penalty selected separately per feature set on validation", "penalty_grid": list(PENALTIES), "selected": selected, "normalization": "features and target standardized from train only; final refit on train+validation", "portfolio": "none; forecast diagnostics only"},
        "validation_mse_standardized": validation,
        "holdout": results,
        "holdout_mean_monthly_rank_ic": rank_ic,
        "limitations": ["Eight current survivors, no delisted securities or point-in-time universe.", "The pair graph is a fixed hypothesis graph; relation validity, publication dates, and economic strengths are not reconstructed over time.", "The graph model is a transparent one-hop feature augmentation, not a learned GCN, GraphSAGE, or GAT.", "A single historical path with common monthly shocks; no naive row-wise confidence intervals.", "No transaction costs, portfolio construction, turnover, taxes, financing, borrow, capacity, or market impact.", "The graph model has five additional predictors; the rewired degree-preserving graph is a control for generic feature expansion, but does not remove all model-selection uncertainty."],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "market_metrics.json").write_text(json.dumps(output, indent=2) + "\n")
    table = [r"\begin{tabular}{lrrr}\toprule", "Holdout model & MSE / mean baseline & $R^2$ & Mean monthly rank IC " + r"\\", r"\midrule"]
    for name, values in results.items():
        ic = rank_ic.get(name)
        ic_text = f"{ic:.3f}" if ic is not None else r"\textemdash"
        table.append(f"{name} & {values['mse_ratio_to_mean']:.3f} & {values['r2']:.3f} & {ic_text} " + r"\\")
    table.append(r"\bottomrule\end{tabular}")
    (OUT / "market_results_table.tex").write_text("\n".join(table) + "\n")

    fig, ax = plt.subplots(figsize=(6.3, 3.9))
    names = list(results)
    labels = ["Training-mean\nbaseline", "Own-feature\nridge", "Structural\ngraph", "Rewired\ngraph"]
    vals = [(results[name]["mse_ratio_to_mean"] - 1.0) * 10000 for name in names]
    ax.bar(labels, vals, color=["#777777", "#009E73", "#0072B2", "#CC79A7"])
    ax.axhline(0, color="#D55E00", ls="--", lw=.9)
    ax.set(ylabel="Excess holdout MSE (bp of baseline)", title="Next-month forecast comparison")
    ax.grid(axis="y", alpha=.2); fig.tight_layout()
    fig.savefig(OUT / "market_holdout.pdf", metadata={"CreationDate": None, "ModDate": None}); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    colors = ["#0072B2", "#009E73", "#D55E00", "#CC79A7"]
    for idx, ((left, right), color) in enumerate(zip(STRUCTURAL_PAIRS, colors)):
        y = 3 - idx
        ax.plot([0, 1], [y, y], color=color, lw=2)
        ax.scatter([0, 1], [y, y], s=2900, color=color, zorder=3)
        ax.text(0, y, left, ha="center", va="center", color="white", fontsize=9, weight="bold")
        ax.text(1, y, right, ha="center", va="center", color="white", fontsize=9, weight="bold")
        ax.text(1.42, y, ["dual-class issuer", "integrated oil", "retail", "US banks"][idx], va="center", fontsize=9)
    ax.set(xlim=(-.5, 2.8), ylim=(-.6, 3.7), title="Predeclared degree-one asset graph")
    ax.axis("off"); fig.tight_layout()
    fig.savefig(OUT / "market_graph.pdf", metadata={"CreationDate": None, "ModDate": None}); plt.close(fig)

    manifest = {"experiment_id": output["experiment_id"], "inputs": {}, "outputs": {}}
    for symbol, file_id in FILES.items():
        source = SNAPSHOT / f"{file_id}_yahoo_finance_yfinance_{symbol}.json"
        manifest["inputs"][str(source.relative_to(ROOT))] = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest["inputs"][str(Path(__file__).relative_to(ROOT))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for name in ("market_metrics.json", "market_results_table.tex", "market_holdout.pdf", "market_graph.pdf"):
        path = OUT / name
        manifest["outputs"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (OUT / "market_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"validation": validation, "holdout": results, "rank_ic": rank_ic, "sample": output["splits"], "selected_penalties": selected}, indent=2))


if __name__ == "__main__":
    main()
