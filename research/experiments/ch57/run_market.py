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
EMBED = 8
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


def sinusoidal(length: int, width: int):
    position = np.zeros((length, width))
    for pos in range(length):
        for i in range(width):
            rate = 10000 ** (-2 * (i // 2) / width)
            position[pos, i] = np.sin(pos * rate) if i % 2 == 0 else np.cos(pos * rate)
    return position


def init_attention(seed: int, n_features: int):
    rng = np.random.default_rng(seed)
    return [
        rng.normal(0.0, 1 / np.sqrt(n_features), (n_features, EMBED)),
        rng.normal(0.0, 1 / np.sqrt(EMBED), (EMBED, EMBED)),
        rng.normal(0.0, 1 / np.sqrt(EMBED), (EMBED, EMBED)),
        rng.normal(0.0, 1 / np.sqrt(EMBED), (EMBED, EMBED)),
        rng.normal(0.0, 0.05, EMBED),
        np.zeros(1),
    ]


def attention_forward(x: np.ndarray, params, position, cache=False):
    embed, wq, wk, wv, out_w, out_b = params
    h = x @ embed + position[None, :, :]
    query = h[:, -1, :] @ wq
    key, value = h @ wk, h @ wv
    score = np.sum(key * query[:, None, :], axis=2) / np.sqrt(EMBED)
    score -= score.max(axis=1, keepdims=True)
    weights = np.exp(score)
    weights /= weights.sum(axis=1, keepdims=True)
    context = np.sum(weights[:, :, None] * value, axis=1)
    pred = (context @ out_w + out_b).ravel()
    if cache:
        return pred, (h, query, key, value, weights, context)
    return pred


def attention_gradients(x, y, params, position):
    pred, cache = attention_forward(x, params, position, cache=True)
    h, query, key, value, weights, context = cache
    error = pred - y
    dy = 2 * error / len(x)
    out_w = params[4]
    d_out_w = context.T @ dy
    d_out_b = np.asarray([dy.sum()])
    d_context = dy[:, None] * out_w[None, :]
    d_weights = np.sum(d_context[:, None, :] * value, axis=2)
    d_score = weights * (d_weights - np.sum(weights * d_weights, axis=1, keepdims=True))
    d_query = np.sum(d_score[:, :, None] * key, axis=1) / np.sqrt(EMBED)
    d_key = d_score[:, :, None] * query[:, None, :] / np.sqrt(EMBED)
    d_value = weights[:, :, None] * d_context[:, None, :]
    d_wq = h[:, -1, :].T @ d_query
    d_wk = np.einsum("blh,bld->hd", h, d_key)
    d_wv = np.einsum("blh,bld->hd", h, d_value)
    d_h = np.einsum("bld,hd->blh", d_key, params[2]) + np.einsum("bld,hd->blh", d_value, params[3])
    d_h[:, -1, :] += d_query @ params[1].T
    d_embed = np.einsum("blf,blh->fh", x, d_h)
    grads = [d_embed, d_wq, d_wk, d_wv, d_out_w, d_out_b]
    for j in range(5):
        grads[j] += 2 * WEIGHT_DECAY * params[j]
    return grads


def train_attention(x, y, xv=None, yv=None, position=None, seed=SEED, epochs=MAX_EPOCHS):
    params = init_attention(seed, x.shape[-1])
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
            grads = attention_gradients(xb, y[ids], params, position)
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
        loss = float(np.mean((attention_forward(xv, params, position) - yv) ** 2))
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
    position = sinusoidal(LOOKBACK, EMBED)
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
    attention_val, attention_curve, selected_epoch = train_attention(x_train, y_train, x_val, y_val, position, SEED)
    attention_val_mse = mse(y_val, attention_forward(x_val, attention_val, position))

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
    attention_final, _, _ = train_attention(x_final, y_final, position=position, seed=SEED + 1, epochs=selected_epoch)
    attention_test = attention_forward(x_test, attention_final, position)
    models = {"Training-mean baseline": mean_test, "AR(5)": ar5_test_pred, "Ridge ARX": ridge_test, "Attention pooling": attention_test}
    base_mse = mse(y_test, mean_test)
    output = {
        name: {"mse_standardized": mse(y_test, pred), "mse_ratio_to_mean": mse(y_test, pred) / base_mse,
               "r2": float(1 - np.sum((y_test - pred) ** 2) / np.sum((y_test - y_test.mean()) ** 2))}
        for name, pred in models.items()
    }
    metrics = {
        "experiment_id": "C57-MKT-ATTN-01",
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
        "protocol": {"models": list(models), "attention": f"single query/key/value attention-pooling component; {x_raw.shape[-1]} input channels, sinusoidal positions, {EMBED}-dimensional embedding, linear output; Adam lr={LR}; batch={BATCH}; weight_decay={WEIGHT_DECAY}; global gradient norm cap={GRAD_CLIP}; not a full stacked Transformer", "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "selected_attention_epochs": selected_epoch, "ridge_penalty_grid": list(RIDGE_GRID), "selected_ridge_penalty": ridge_penalty, "scaling": "training-window only; final refit uses training plus validation", "measure": "forecast diagnostics; no portfolio"},
        "validation": {"mean_mse_standardized": mse(y_val, np.zeros(len(y_val))), "ridge_mse_standardized": ridge_val_mse, "attention_mse_standardized": attention_val_mse, "ridge_ratio_to_mean": ridge_val_mse / mse(y_val, np.zeros(len(y_val))), "attention_ratio_to_mean": attention_val_mse / mse(y_val, np.zeros(len(y_val)))},
        "holdout": output,
        "limitations": ["Current surviving ETF symbols only; no point-in-time universe or delisted funds.", "A single realized price path with overlapping daily windows and common market shocks; no naive row-wise confidence intervals.", "Adjusted prices are retrospective; exchange-specific holidays are represented through the common US-listed ETF calendar.", "No portfolio construction, turnover, taxes, financing, borrow, impact, capacity, or utility evaluation.", "Only one attention-pooling configuration, one feature recipe, and one validation/holdout partition are evaluated; not a full Transformer benchmark.", "Results are descriptive and do not establish forecasting or investment advantage for attention models."],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "market_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    table = [r"\begin{tabular}{lrr}\toprule", "Holdout model & MSE / mean baseline & $R^2$ " + r"\\", r"\midrule"]
    for name, result in output.items():
        table.append(f"{name} & {result['mse_ratio_to_mean']:.3f} & {result['r2']:.3f} " + r"\\")
    table.append(r"\bottomrule\end{tabular}")
    (OUT / "market_results_table.tex").write_text("\n".join(table) + "\n")

    fig, ax = plt.subplots(figsize=(6.3, 3.8))
    epochs = np.arange(1, len(attention_curve) + 1)
    ax.plot(epochs, attention_curve, color="#0072B2", lw=1.2, label="Attention validation MSE")
    ax.axhline(mse(y_val, np.zeros(len(y_val))), color="#555555", ls=":", label="Training-mean baseline")
    ax.axhline(ridge_val_mse, color="#009E73", ls="--", label=f"Ridge ($\\lambda={ridge_penalty:g}$)")
    ax.axvline(selected_epoch, color="#D55E00", ls="-.", lw=.8, label=f"Selected epoch {selected_epoch}")
    ax.set(xlabel="Training epoch", ylabel="2014–2017 validation MSE", title="Daily ETF sequence: validation")
    ax.grid(alpha=.2); ax.legend(frameon=False, fontsize=7); fig.tight_layout()
    fig.savefig(OUT / "market_validation.pdf", metadata={"CreationDate": None, "ModDate": None}); plt.close(fig)

    names = list(output)
    labels = ["Training-mean\nbaseline", "AR(5)", "Ridge ARX", "Attention\npooling"]
    vals = [output[n]["mse_ratio_to_mean"] for n in names]
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ax.bar(labels, vals, color=["#777777", "#7c94b8", "#009E73", "#0072B2"])
    ax.axhline(1, color="#D55E00", ls="--", lw=.9)
    ax.set(ylabel="Holdout MSE / baseline MSE", title="Next-session forecast comparison")
    ax.grid(axis="y", alpha=.2); fig.tight_layout()
    fig.savefig(OUT / "market_holdout.pdf", metadata={"CreationDate": None, "ModDate": None}); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.8))
    axs[0].plot(epochs, attention_curve, color="#0072B2", lw=1.2, label="Attention validation MSE")
    axs[0].axhline(mse(y_val, np.zeros(len(y_val))), color="#555555", ls=":", label="Mean baseline")
    axs[0].axhline(ridge_val_mse, color="#009E73", ls="--", label="Ridge ARX")
    axs[0].axvline(selected_epoch, color="#D55E00", ls="-.", lw=.8, label=f"Selected epoch {selected_epoch}")
    axs[0].set(xlabel="Training epoch", ylabel="Validation MSE", title="2014–2017 validation")
    axs[0].grid(alpha=.2); axs[0].legend(frameon=False, fontsize=6)
    axs[1].bar(labels, vals, color=["#777777", "#7c94b8", "#009E73", "#0072B2"])
    axs[1].axhline(1, color="#D55E00", ls="--", lw=.9)
    axs[1].set(xlabel="2018–2026 holdout", ylabel="MSE / mean baseline MSE", title="Forecast comparison")
    axs[1].tick_params(axis="x", labelsize=7); axs[1].grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT / "market_comparison.pdf", metadata={"CreationDate": None, "ModDate": None}); plt.close(fig)

    manifest = {"experiment_id": metrics["experiment_id"], "inputs": {}, "outputs": {}}
    for symbol, file_id in SYMBOL_FILES.items():
        source = SNAPSHOT / f"{file_id}_yahoo_finance_yfinance_{symbol}.json"
        manifest["inputs"][str(source.relative_to(ROOT))] = hashlib.sha256(source.read_bytes()).hexdigest()
    source = SNAPSHOT / f"{BENCHMARK_FILE['SPY']}_yahoo_finance_yfinance_SPY.json"
    manifest["inputs"][str(source.relative_to(ROOT))] = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest["inputs"][str(Path(__file__).relative_to(ROOT))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for name in ("market_metrics.json", "market_results_table.tex", "market_validation.pdf", "market_holdout.pdf", "market_comparison.pdf"):
        path = OUT / name
        manifest["outputs"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (OUT / "market_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"validation": metrics["validation"], "holdout": output, "sample": metrics["splits"], "selected_epoch": selected_epoch, "ridge_penalty": ridge_penalty}, indent=2))


if __name__ == "__main__":
    main()
