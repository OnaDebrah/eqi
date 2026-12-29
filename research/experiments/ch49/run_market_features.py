"""Chronological feature-representation illustration on cached ETF prices."""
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
OUT = Path(__file__).resolve().parent
SNAPSHOT = ROOT / "datasets/raw/market-pilot-20261212T152702Z"
FILES = {
    "SPY": "01", "QQQ": "02", "IWM": "03", "EFA": "04", "EEM": "05",
    "TLT": "06", "IEF": "07", "LQD": "08", "GLD": "09", "VNQ": "10", "DBC": "11",
}
TRAIN_END = "2016-12-30"
TEST_START = "2017-01-03"
HORIZON = 5
D = 0.4
THRESHOLD = 1e-4
MAX_LAGS = 250


def load(symbol: str) -> pd.Series:
    path = SNAPSHOT / f"{FILES[symbol]}_yahoo_finance_yfinance_{symbol}.json"
    bars = json.loads(path.read_text())["payload"]["bars"]
    frame = pd.DataFrame(bars)
    dates = pd.to_datetime(frame["t"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    close = pd.to_numeric(frame["Adj Close"], errors="coerce")
    series = pd.Series(close.to_numpy(), index=dates, name=symbol).dropna()
    if not series.index.is_unique or not series.index.is_monotonic_increasing:
        raise ValueError(f"{symbol}: dates must be unique and increasing")
    return series


def fractional_weights() -> list[float]:
    weights = [1.0]
    for k in range(1, MAX_LAGS + 1):
        value = -weights[-1] * (D - k + 1.0) / k
        if abs(value) < THRESHOLD:
            break
        weights.append(value)
    return weights


def fit_mse_ratio(feature: pd.Series, target: pd.Series, train: pd.Series, test: pd.Series) -> dict:
    x_train = feature.loc[train].to_numpy(dtype=float)
    y_train = target.loc[train].to_numpy(dtype=float)
    x_test = feature.loc[test].to_numpy(dtype=float)
    y_test = target.loc[test].to_numpy(dtype=float)
    mean_x = float(x_train.mean())
    scale_x = float(x_train.std(ddof=1))
    if not np.isfinite(scale_x) or scale_x <= 1e-14:
        prediction = np.full(len(y_test), float(y_train.mean()))
    else:
        z_train = (x_train - mean_x) / scale_x
        z_test = (x_test - mean_x) / scale_x
        mean_y = float(y_train.mean())
        slope = float(np.dot(z_train, y_train - mean_y) / np.dot(z_train, z_train))
        prediction = mean_y + slope * z_test
    baseline = float(y_train.mean())
    mse = float(np.mean((y_test - prediction) ** 2))
    baseline_mse = float(np.mean((y_test - baseline) ** 2))
    return {"test_mse": mse, "test_baseline_mse": baseline_mse, "test_mse_ratio": mse / baseline_mse}


prices = pd.concat([load(symbol) for symbol in FILES], axis=1, join="inner").dropna()
log_prices = np.log(prices)
forward_target = log_prices.shift(-HORIZON) - log_prices
target_end = pd.Series(log_prices.index, index=log_prices.index).shift(-HORIZON)
weights = fractional_weights()
features = {"log_level": log_prices, "daily_log_return": log_prices.diff()}
frac = pd.DataFrame(np.nan, index=log_prices.index, columns=log_prices.columns)
w_array = np.asarray(weights, dtype=float)
for col in log_prices.columns:
    values = log_prices[col].to_numpy(dtype=float)
    transformed = np.convolve(values, w_array, mode="full")[: len(values)]
    transformed[: len(w_array) - 1] = np.nan
    frac[col] = transformed
features["fractional_d_0_4"] = frac

index = log_prices.index
train_cutoff = pd.Timestamp(TRAIN_END)
test_cutoff = pd.Timestamp(TEST_START)
records = {}
for symbol in FILES:
    valid = forward_target[symbol].notna() & target_end.notna()
    # Use the same fully warmed observations for every feature representation.
    valid &= features["fractional_d_0_4"][symbol].notna()
    train_mask = valid & (index <= train_cutoff) & (target_end <= train_cutoff)
    test_mask = valid & (index >= test_cutoff)
    train_index = index[train_mask]
    test_index = index[test_mask]
    target = forward_target[symbol]
    records[symbol] = {
        "training_observations": int(train_mask.sum()),
        "test_observations": int(test_mask.sum()),
        "train_start": str(train_index[0].date()),
        "train_end_feature_date": str(train_index[-1].date()),
        "train_end_label_date": str(pd.Timestamp(target_end.loc[train_index[-1]]).date()),
        "test_start_feature_date": str(test_index[0].date()),
        "test_end_feature_date": str(test_index[-1].date()),
        "test_end_label_date": str(pd.Timestamp(target_end.loc[test_index[-1]]).date()),
        "representations": {},
    }
    for name, frame in features.items():
        records[symbol]["representations"][name] = fit_mse_ratio(frame[symbol], target, train_mask, test_mask)

summary = {}
for name in features:
    ratios = [records[s]["representations"][name]["test_mse_ratio"] for s in FILES]
    summary[name] = {
        "median_test_mse_ratio_to_train_mean": float(np.median(ratios)),
        "mean_test_mse_ratio_to_train_mean": float(np.mean(ratios)),
        "assets_below_baseline": int(sum(value < 1.0 for value in ratios)),
    }
result = {
    "experiment_id": "C49-MKT-FEATURE-01",
    "status": "exploratory_chronological_feature_illustration",
    "source": "Yahoo Finance daily adjusted-close bars, cached local snapshot",
    "snapshot_id": "market-pilot-20261212T152702Z",
    "universe": list(FILES),
    "universe_rule": "11 current ETF symbols in the cached snapshot; not point-in-time or survivorship-free.",
    "sample": {"common_price_start": str(prices.index[0].date()), "common_price_end": str(prices.index[-1].date()), "training_feature_cutoff": TRAIN_END, "test_feature_start": TEST_START},
    "feature_protocol": {"target": f"forward {HORIZON}-session log return", "features": ["log adjusted-close level", "one-session log return", f"fractional difference d={D}, threshold={THRESHOLD}, maximum lag={MAX_LAGS}"], "fractional_filter_length": len(weights), "fit": "per-asset univariate OLS with intercept; feature standardization and target-mean baseline fitted only on training observations", "purge": f"training labels whose end date exceeds {TRAIN_END} are excluded", "test": "single chronological evaluation; no test refit or feature selection"},
    "summary": summary,
    "by_asset": records,
    "limitations": [
        "The ETF universe contains current symbols only and is not point-in-time or survivorship-free.",
        "Adjusted closes are retrospective total-return proxies and do not provide point-in-time tradable marks.",
        "Forward five-session labels overlap; the per-asset scores are descriptive and no independent-observation confidence interval is claimed.",
        "Univariate linear models, one chronological split, and no transaction costs or portfolio construction do not establish investable predictability.",
        "The fractional filter uses a fixed d and truncation chosen for illustration; it is not selected or calibrated on market outcomes.",
    ],
}
(OUT / "market_feature_metrics.json").write_text(json.dumps(result, indent=2) + "\n")

def tex_num(x: float) -> str:
    return f"{x:.3f}"


table = [r"\begin{tabular}{lrrr}\toprule", r"ETF & Log level & Daily return & Fractional difference \\", r"\midrule"]
for symbol in FILES:
    reps = records[symbol]["representations"]
    table.append(
        f"{symbol} & {tex_num(reps['log_level']['test_mse_ratio'])} & "
        f"{tex_num(reps['daily_log_return']['test_mse_ratio'])} & "
        f"{tex_num(reps['fractional_d_0_4']['test_mse_ratio'])} " + r"\\"
    )
table.append(r"\midrule")
table.append(
    "Median across ETFs & "
    + " & ".join(tex_num(summary[name]["median_test_mse_ratio_to_train_mean"]) for name in features)
    + " " + r"\\"
)
table.append(r"\bottomrule\end{tabular}")
(OUT / "market_feature_table.tex").write_text("\n".join(table) + "\n")

fig, ax = plt.subplots(figsize=(7.1, 4.5))
y = np.arange(len(FILES))
offsets = {"log_level": -0.18, "daily_log_return": 0.0, "fractional_d_0_4": 0.18}
styles = {"log_level": ("o", "#0072B2", "Log level"), "daily_log_return": ("s", "#D55E00", "Daily return"), "fractional_d_0_4": ("^", "#009E73", "Fractional difference")}
for name, (marker, color, label) in styles.items():
    vals = [records[s]["representations"][name]["test_mse_ratio"] for s in FILES]
    ax.scatter(vals, y + offsets[name], marker=marker, color=color, s=38, label=label, zorder=3)
ax.axvline(1.0, color="0.35", lw=1.0, ls="--", label="Train-mean baseline")
ax.set_xscale("log")
ax.xaxis.set_major_locator(plt.FixedLocator([1.0, 1.05, 1.1, 1.15]))
ax.xaxis.set_major_formatter(plt.FormatStrFormatter("%.2f"))
ax.xaxis.set_minor_locator(plt.NullLocator())
ax.set_yticks(y, list(FILES))
ax.invert_yaxis()
ax.set_xlabel("Holdout MSE / training-mean baseline MSE (log scale)")
ax.set_ylabel("ETF")
ax.set_title("Feature representations: five-session return forecast")
ax.grid(axis="x", alpha=.22)
ax.legend(frameon=False, fontsize=8, loc="best")
fig.tight_layout()
fig.savefig(OUT / "market_feature_mse.pdf", metadata={"CreationDate": None, "ModDate": None})
plt.close(fig)

manifest = {"experiment_id": result["experiment_id"], "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(), "input_snapshot": result["snapshot_id"], "inputs": {}, "outputs": {}}
for symbol, number in FILES.items():
    path = SNAPSHOT / f"{number}_yahoo_finance_yfinance_{symbol}.json"
    manifest["inputs"][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
manifest["inputs"][str(Path(__file__).relative_to(ROOT))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
for name in ("market_feature_metrics.json", "market_feature_table.tex", "market_feature_mse.pdf"):
    path = OUT / name
    manifest["outputs"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
(OUT / "market_feature_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({"summary": summary, "fractional_filter_length": len(weights), "sample": result["sample"]}, indent=2))
