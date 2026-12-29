"""Exploratory C56 daily ETF sequence forecast using a cached Yahoo snapshot."""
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
SYMBOL_FILES = {"EWA": "12", "EWC": "13", "EEM": "14", "VWO": "15"}
BENCHMARK_FILE = {"SPY": "01"}
LOOKBACK = 20
TRAIN_END = pd.Timestamp("2013-12-31")
VAL_START = pd.Timestamp("2014-01-01")
VAL_END = pd.Timestamp("2017-12-31")
TEST_START = pd.Timestamp("2018-01-01")
RIDGE_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
SEED = 560256
HIDDEN = 12
MAX_EPOCHS = 60
PATIENCE = 7
BATCH = 128
LR = 0.001
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0


def load_bars(symbol: str, file_id: str) -> pd.DataFrame:
    path = SNAPSHOT / f"{file_id}_yahoo_finance_yfinance_{symbol}.json"
    payload = json.loads(path.read_text())["payload"]["bars"]
    frame = pd.DataFrame(payload)
    dates = pd.to_datetime(frame["t"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    result = pd.DataFrame({
        "adj_close": pd.to_numeric(frame["Adj Close"], errors="coerce").to_numpy(),
        "volume": pd.to_numeric(frame["Volume"], errors="coerce").to_numpy(),
    }, index=dates)
    return result[~result.index.duplicated(keep="last")].sort_index()


def build_panel():
    bars = {symbol: load_bars(symbol, file_id) for symbol, file_id in SYMBOL_FILES.items()}
    closes = pd.concat({s: x.adj_close for s, x in bars.items()}, axis=1, join="inner").dropna()
    volume = pd.concat({s: x.volume for s, x in bars.items()}, axis=1, join="inner").reindex(closes.index)
    returns = np.log(closes).diff()
    spy_bars = load_bars("SPY", BENCHMARK_FILE["SPY"])
    market_return = np.log(spy_bars.adj_close).diff().reindex(closes.index)
    # Volume is available only at the close; the trailing median includes that
    # close and uses no future observations.
    log_relative_volume = np.log(volume / volume.rolling(20, min_periods=20).median())
    features = {}
    for symbol in SYMBOL_FILES:
        features[symbol] = pd.DataFrame({
            "asset_log_return": returns[symbol],
            "asset_abs_log_return": returns[symbol].abs(),
            "asset_log_relative_volume": log_relative_volume[symbol],
            "spy_log_return": market_return,
            "spy_abs_log_return": market_return.abs(),
        }, index=closes.index)
    return closes, returns, features, bars, market_return


def make_sequences(returns: pd.DataFrame, features: dict[str, pd.DataFrame]):
    x_rows, y_rows, date_rows, asset_rows = [], [], [], []
    for symbol, frame in features.items():
        x = frame.to_numpy(dtype=float)
        r = returns[symbol].to_numpy(dtype=float)
        dates = frame.index
        for origin in range(LOOKBACK - 1, len(frame) - 1):
            window = x[origin - LOOKBACK + 1:origin + 1]
            label = r[origin + 1]
            if np.isfinite(window).all() and np.isfinite(label):
                x_rows.append(window)
                y_rows.append(label)
                date_rows.append(dates[origin])
                asset_rows.append(symbol)
    return np.asarray(x_rows), np.asarray(y_rows), pd.DatetimeIndex(date_rows), np.asarray(asset_rows)


def scale_features(x_train: np.ndarray, *others: np.ndarray):
    flat = x_train.reshape(-1, x_train.shape[-1])
    mean = flat.mean(axis=0)
    scale = flat.std(axis=0, ddof=1)
    scale = np.where(scale < 1e-10, 1.0, scale)
    return [(x - mean) / scale for x in (x_train, *others)], mean, scale


def ridge_fit(x: np.ndarray, y: np.ndarray, penalty: float):
    design = np.column_stack([np.ones(len(x)), x])
    regularizer = np.eye(design.shape[1]) * penalty
    regularizer[0, 0] = 0.0
    coef = np.linalg.solve(design.T @ design / len(y) + regularizer, design.T @ y / len(y))
    return coef


def ridge_predict(x: np.ndarray, coef: np.ndarray):
    return np.column_stack([np.ones(len(x)), x]) @ coef


def init_rnn(seed: int, n_features: int):
    rng = np.random.default_rng(seed)
    return [
        rng.normal(0.0, np.sqrt(1 / n_features), (HIDDEN, n_features)),
        rng.normal(0.0, np.sqrt(1 / HIDDEN), (HIDDEN, HIDDEN)),
        np.zeros(HIDDEN),
        rng.normal(0.0, 0.05, HIDDEN),
        np.zeros(1),
    ]


def rnn_forward(x: np.ndarray, params, cache=False):
    wx, wh, bias, out_w, out_b = params
    state = np.zeros((len(x), HIDDEN))
    states, previous = [], []
    for step in range(x.shape[1]):
        previous.append(state)
        state = np.tanh(x[:, step, :] @ wx.T + state @ wh.T + bias)
        states.append(state)
    pred = (state @ out_w + out_b).ravel()
    return (pred, states, previous) if cache else pred


def train_rnn(x, y, xv=None, yv=None, seed=SEED, epochs=MAX_EPOCHS):
    params = init_rnn(seed, x.shape[-1])
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    best, best_loss, best_epoch, patience = None, np.inf, epochs, 0
    curve, step = [], 0
    rng = np.random.default_rng(seed + 11)
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(x))
        for start in range(0, len(order), BATCH):
            ids = order[start:start + BATCH]
            xb, yb = x[ids], y[ids, None]
            pred, states, previous = rnn_forward(xb, params, cache=True)
            error = pred[:, None] - yb
            dy = 2.0 * error / len(ids)
            wx, wh, bias, out_w, _ = params
            g_wx, g_wh = np.zeros_like(wx), np.zeros_like(wh)
            g_bias = np.zeros_like(bias)
            dh = dy * out_w[None, :]
            for t in range(x.shape[1] - 1, -1, -1):
                state = states[t]
                dz = dh * (1.0 - state * state)
                g_wx += dz.T @ xb[:, t, :]
                g_wh += dz.T @ previous[t]
                g_bias += dz.sum(axis=0)
                dh = dz @ wh
            g_out_w = (states[-1].T @ dy).ravel()
            g_out_b = np.asarray([dy.sum()])
            grads = [g_wx + 2 * WEIGHT_DECAY * wx, g_wh + 2 * WEIGHT_DECAY * wh, g_bias,
                     g_out_w + 2 * WEIGHT_DECAY * out_w, g_out_b]
            norm = np.sqrt(sum(float(np.sum(g * g)) for g in grads))
            if norm > GRAD_CLIP:
                grads = [g * (GRAD_CLIP / norm) for g in grads]
            step += 1
            for j, grad in enumerate(grads):
                first[j] = 0.9 * first[j] + 0.1 * grad
                second[j] = 0.999 * second[j] + 0.001 * grad * grad
                params[j] -= LR * (first[j] / (1 - 0.9 ** step)) / (np.sqrt(second[j] / (1 - 0.999 ** step)) + 1e-8)
        if xv is None:
            continue
        loss = float(np.mean((rnn_forward(xv, params) - yv) ** 2))
        curve.append(loss)
        if loss < best_loss - 1e-9:
            best_loss, best_epoch = loss, epoch
            best = [p.copy() for p in params]
            patience = 0
        else:
            patience += 1
        if patience >= PATIENCE:
            break
    if xv is None:
        return params, curve, epochs
    return best, curve, best_epoch


def mse(y, pred):
    return float(np.mean((y - pred) ** 2))


def main():
    closes, returns, features, bars, market_return = build_panel()
    x_raw, y_raw, dates, assets = make_sequences(returns, features)
    train = dates <= TRAIN_END
    valid = (dates >= VAL_START) & (dates <= VAL_END)
    final_train = dates <= VAL_END
    test = dates >= TEST_START
    (x_train, x_val), x_mean, x_scale = scale_features(x_raw[train], x_raw[valid])
    y_mean = float(y_raw[train].mean())
    y_scale = max(float(y_raw[train].std(ddof=1)), 1e-10)
    y_train, y_val = (y_raw[train] - y_mean) / y_scale, (y_raw[valid] - y_mean) / y_scale
    x_train_flat, x_val_flat = x_train.reshape(len(x_train), -1), x_val.reshape(len(x_val), -1)
    ridge_candidates = []
    for penalty in RIDGE_GRID:
        coef = ridge_fit(x_train_flat, y_train, penalty)
        ridge_candidates.append((mse(y_val, ridge_predict(x_val_flat, coef)), penalty))
    ridge_val_mse, ridge_penalty = min(ridge_candidates, key=lambda x: x[0])
    rnn_val, rnn_curve, selected_epoch = train_rnn(x_train, y_train, x_val, y_val, SEED)
    rnn_val_mse = mse(y_val, rnn_forward(x_val, rnn_val))

    (x_final, x_test), x_mean_final, x_scale_final = scale_features(x_raw[final_train], x_raw[test])
    y_mean_final = float(y_raw[final_train].mean())
    y_scale_final = max(float(y_raw[final_train].std(ddof=1)), 1e-10)
    y_final = (y_raw[final_train] - y_mean_final) / y_scale_final
    x_final_flat, x_test_flat = x_final.reshape(len(x_final), -1), x_test.reshape(len(x_test), -1)
    ridge_final = ridge_fit(x_final_flat, y_final, ridge_penalty)
    y_test = (y_raw[test] - y_mean_final) / y_scale_final
    mean_test = np.zeros(len(y_test))
    ridge_test = ridge_predict(x_test_flat, ridge_final)
    # AR(5) uses the return channel only, taken from the final five observations.
    ar5_train = x_final[:, -5:, 0].reshape(len(x_final), -1)
    ar5_test = x_test[:, -5:, 0].reshape(len(x_test), -1)
    ar5_coef = ridge_fit(ar5_train, y_final, 1e-8)
    ar5_test_pred = ridge_predict(ar5_test, ar5_coef)
    rnn_final, _, _ = train_rnn(x_final, y_final, seed=SEED + 1, epochs=selected_epoch)
    rnn_test = rnn_forward(x_test, rnn_final)
    models = {"Training-mean baseline": mean_test, "AR(5)": ar5_test_pred, "Ridge ARX": ridge_test, "One-layer RNN": rnn_test}
    base_mse = mse(y_test, mean_test)
    output = {
        name: {"mse_standardized": mse(y_test, pred), "mse_ratio_to_mean": mse(y_test, pred) / base_mse,
               "r2": float(1 - np.sum((y_test - pred) ** 2) / np.sum((y_test - y_test.mean()) ** 2))}
        for name, pred in models.items()
    }
    metrics = {
        "experiment_id": "C56-MKT-TEMP-01",
        "status": "exploratory_chronological_market_data_forecast_illustration",
        "source": "Cached Yahoo Finance daily adjusted-close and volume bars",
        "snapshot_id": "market-pilot-20261212T162009Z",
        "symbols": list(SYMBOL_FILES),
        "market_context_symbol": "SPY",
            "universe_rule": "Four current surviving, US-listed regional equity ETFs; SPY supplies a separate broad-market context; no point-in-time membership or delisted funds.",
        "daily_common_start": str(closes.index[0].date()),
        "daily_common_end": str(closes.index[-1].date()),
        "lookback_sessions": LOOKBACK,
        "target": "next-session adjusted-close log return",
        "features": ["asset log return", "absolute asset log return", "log volume / trailing 20-session median volume", "SPY log return", "absolute SPY log return"],
        "splits": {"training_origin_end": str(TRAIN_END.date()), "validation_start": str(VAL_START.date()), "validation_end": str(VAL_END.date()), "holdout_start": str(TEST_START.date()), "holdout_end": str(dates[test].max().date()), "training_rows": int(train.sum()), "validation_rows": int(valid.sum()), "holdout_rows": int(test.sum())},
        "protocol": {"models": list(models), "rnn": f"{x_raw.shape[-1]} inputs, {HIDDEN} tanh units, linear output; Adam lr={LR}; batch={BATCH}; weight_decay={WEIGHT_DECAY}; global gradient norm cap={GRAD_CLIP}", "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "selected_rnn_epochs": selected_epoch, "ridge_penalty_grid": list(RIDGE_GRID), "selected_ridge_penalty": ridge_penalty, "scaling": "training-window only; final refit uses training plus validation", "measure": "forecast diagnostics; no portfolio"},
        "validation": {"mean_mse_standardized": mse(y_val, np.zeros(len(y_val))), "ridge_mse_standardized": ridge_val_mse, "rnn_mse_standardized": rnn_val_mse, "ridge_ratio_to_mean": ridge_val_mse / mse(y_val, np.zeros(len(y_val))), "rnn_ratio_to_mean": rnn_val_mse / mse(y_val, np.zeros(len(y_val)))},
        "holdout": output,
        "limitations": ["Current surviving ETF symbols only; no point-in-time universe or delisted funds.", "A single realized price path with overlapping daily windows and common market shocks; no naive row-wise confidence intervals.", "Adjusted prices are retrospective; exchange-specific holidays are represented through the common US-listed ETF calendar.", "No portfolio construction, turnover, taxes, financing, borrow, impact, capacity, or utility evaluation.", "Only one RNN configuration, one feature recipe, and one validation/holdout partition are evaluated.", "Results are descriptive and do not establish forecasting or investment advantage for recurrent networks."],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "market_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    table = [r"\begin{tabular}{lrr}\toprule", "Holdout model & MSE / mean baseline & $R^2$ " + r"\\", r"\midrule"]
    for name, result in output.items():
        table.append(f"{name} & {result['mse_ratio_to_mean']:.3f} & {result['r2']:.3f} " + r"\\")
    table.append(r"\bottomrule\end{tabular}")
    (OUT / "market_results_table.tex").write_text("\n".join(table) + "\n")

    fig, ax = plt.subplots(figsize=(6.3, 3.8))
    epochs = np.arange(1, len(rnn_curve) + 1)
    ax.plot(epochs, rnn_curve, color="#0072B2", lw=1.2, label="RNN validation MSE")
    ax.axhline(mse(y_val, np.zeros(len(y_val))), color="#555555", ls=":", label="Training-mean baseline")
    ax.axhline(ridge_val_mse, color="#009E73", ls="--", label=f"Ridge ($\\lambda={ridge_penalty:g}$)")
    ax.axvline(selected_epoch, color="#D55E00", ls="-.", lw=.8, label=f"Selected epoch {selected_epoch}")
    ax.set(xlabel="Training epoch", ylabel="2014–2017 validation MSE", title="Daily ETF sequence: validation")
    ax.grid(alpha=.2); ax.legend(frameon=False, fontsize=7); fig.tight_layout()
    fig.savefig(OUT / "market_validation.pdf", metadata={"CreationDate": None, "ModDate": None}); plt.close(fig)

    names = list(output)
    labels = ["Training-mean\nbaseline", "AR(5)", "Ridge ARX", "One-layer\nRNN"]
    vals = [output[n]["mse_ratio_to_mean"] for n in names]
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ax.bar(labels, vals, color=["#777777", "#7c94b8", "#009E73", "#0072B2"])
    ax.axhline(1, color="#D55E00", ls="--", lw=.9)
    ax.set(ylabel="Holdout MSE / baseline MSE", title="Next-session forecast comparison")
    ax.grid(axis="y", alpha=.2); fig.tight_layout()
    fig.savefig(OUT / "market_holdout.pdf", metadata={"CreationDate": None, "ModDate": None}); plt.close(fig)

    manifest = {"experiment_id": metrics["experiment_id"], "inputs": {}, "outputs": {}}
    for symbol, file_id in SYMBOL_FILES.items():
        source = SNAPSHOT / f"{file_id}_yahoo_finance_yfinance_{symbol}.json"
        manifest["inputs"][str(source.relative_to(ROOT))] = hashlib.sha256(source.read_bytes()).hexdigest()
    source = SNAPSHOT / f"{BENCHMARK_FILE['SPY']}_yahoo_finance_yfinance_SPY.json"
    manifest["inputs"][str(source.relative_to(ROOT))] = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest["inputs"][str(Path(__file__).relative_to(ROOT))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for name in ("market_metrics.json", "market_results_table.tex", "market_validation.pdf", "market_holdout.pdf"):
        path = OUT / name
        manifest["outputs"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (OUT / "market_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"validation": metrics["validation"], "holdout": output, "sample": metrics["splits"], "selected_epoch": selected_epoch, "ridge_penalty": ridge_penalty}, indent=2))


if __name__ == "__main__":
    main()
