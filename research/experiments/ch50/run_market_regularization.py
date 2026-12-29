"""Chronological OLS/ridge illustration using cached ETF monthly returns."""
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
LAMBDA_GRID = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
TRAIN_END = pd.Timestamp("2013-12-31")
VALIDATION_START = pd.Timestamp("2014-01-31")
VALIDATION_END = pd.Timestamp("2016-12-31")
TEST_START = pd.Timestamp("2017-01-31")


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


prices = pd.concat([load(symbol) for symbol in FILES], axis=1, join="inner").dropna()
monthly_prices = prices.resample("ME").last().dropna()
# Remove the incomplete final calendar month from the December 2026 source snapshot.
monthly_prices = monthly_prices.loc[monthly_prices.index < pd.Timestamp("2026-12-01")]
log_prices = np.log(monthly_prices)
monthly_returns = log_prices.diff()

feature_series = {}
for lag in (1, 3, 6, 12):
    feature_series[f"momentum_{lag}m"] = log_prices.diff(lag).stack()
feature_series["volatility_3m"] = monthly_returns.rolling(3).std().stack()
features = pd.concat(feature_series, axis=1)
features.index = features.index.set_names(["date", "asset"])

target = monthly_returns.shift(-1).stack().rename("next_month_return")
target.index = target.index.set_names(["date", "asset"])
panel = features.join(target, how="inner").dropna()
dates = panel.index.get_level_values("date")
train_mask = dates <= TRAIN_END
validation_mask = (dates >= VALIDATION_START) & (dates <= VALIDATION_END)
final_train_mask = dates <= VALIDATION_END
test_mask = dates >= TEST_START

X = panel[features.columns].to_numpy(dtype=float)
y = panel["next_month_return"].to_numpy(dtype=float)


def fit_standardized(mask: np.ndarray, penalty: float) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    xtrain = X[mask]
    ytrain = y[mask]
    mean_x = xtrain.mean(axis=0)
    scale_x = xtrain.std(axis=0, ddof=1)
    scale_x = np.where(scale_x > 1e-12, scale_x, 1.0)
    ztrain = (xtrain - mean_x) / scale_x
    design = np.column_stack([np.ones(len(ztrain)), ztrain])
    gram = design.T @ design / len(ytrain)
    cross = design.T @ ytrain / len(ytrain)
    regularizer = np.diag([0.0] + [penalty] * ztrain.shape[1])
    if penalty == 0:
        coef = np.linalg.lstsq(design, ytrain, rcond=None)[0]
    else:
        coef = np.linalg.solve(gram + regularizer, cross)
    return mean_x, scale_x, float(ytrain.mean()), coef


def predict(mask: np.ndarray, fit: tuple[np.ndarray, np.ndarray, float, np.ndarray]) -> np.ndarray:
    mean_x, scale_x, _, coef = fit
    z = (X[mask] - mean_x) / scale_x
    return coef[0] + z @ coef[1:]


def mse(y_true: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean((y_true - pred) ** 2))


def fit_metrics(training_mask: np.ndarray, evaluation_mask: np.ndarray, penalty: float) -> dict:
    fit = fit_standardized(training_mask, penalty)
    prediction = predict(evaluation_mask, fit)
    return {"mse": mse(y[evaluation_mask], prediction), "coefficient_l2_norm": float(np.linalg.norm(fit[3][1:]))}


train_baseline = float(y[train_mask].mean())
validation_baseline_mse = mse(y[validation_mask], np.full(int(validation_mask.sum()), train_baseline))
validation_results = {"OLS": fit_metrics(train_mask, validation_mask, 0.0)}
for penalty in LAMBDA_GRID:
    validation_results[f"ridge_{penalty:g}"] = fit_metrics(train_mask, validation_mask, penalty)
selected_lambda = min(LAMBDA_GRID, key=lambda value: validation_results[f"ridge_{value:g}"]["mse"])

test_baseline = float(y[final_train_mask].mean())
test_baseline_mse = mse(y[test_mask], np.full(int(test_mask.sum()), test_baseline))
test_ols = fit_metrics(final_train_mask, test_mask, 0.0)
test_ridge = fit_metrics(final_train_mask, test_mask, selected_lambda)

correlation = panel.loc[final_train_mask, list(features.columns)].corr().to_numpy()
upper = correlation[np.triu_indices_from(correlation, k=1)]
result = {
    "experiment_id": "C50-MKT-RIDGE-01",
    "status": "exploratory_chronological_regularization_illustration",
    "source": "Yahoo Finance daily adjusted-close bars, cached local snapshot; converted to month-end features",
    "snapshot_id": "market-pilot-20261212T152702Z",
    "universe": list(FILES),
    "universe_rule": "11 current ETF symbols in the cached panel; not point-in-time or survivorship-free.",
    "sample": {"common_price_start": str(monthly_prices.index[0].date()), "common_price_end": str(monthly_prices.index[-1].date()), "training_feature_end": str(TRAIN_END.date()), "validation_feature_start": str(VALIDATION_START.date()), "validation_feature_end": str(VALIDATION_END.date()), "test_feature_start": str(TEST_START.date()), "test_feature_end": str(panel.index.get_level_values("date")[test_mask].max().date())},
    "features": list(features.columns),
    "target": "next-month adjusted-close log return; feature at month-end t predicts return ending at month-end t+1",
    "model": "Pooled linear regression over asset-month rows; feature means/scales fit only on training dates; intercept unpenalized.",
    "ridge_objective": "(1/(2n))*squared_error + (lambda/2)*sum(standardized_feature_coefficients^2)",
    "validation": {"penalty_grid": list(LAMBDA_GRID), "training_rows": int(train_mask.sum()), "validation_rows": int(validation_mask.sum()), "baseline_mse": validation_baseline_mse, "mse_by_model": validation_results, "selected_lambda": selected_lambda, "selection_rule": "minimum validation MSE; smallest lambda breaks ties"},
    "test": {"training_rows_after_refit": int(final_train_mask.sum()), "test_rows": int(test_mask.sum()), "baseline_mse": test_baseline_mse, "ols": {**test_ols, "mse_ratio_to_baseline": test_ols["mse"] / test_baseline_mse}, "selected_ridge": {**test_ridge, "lambda": selected_lambda, "mse_ratio_to_baseline": test_ridge["mse"] / test_baseline_mse}, "ols_to_ridge_mse_ratio": test_ols["mse"] / test_ridge["mse"]},
    "predictor_dependence": {"median_absolute_pairwise_training_correlation": float(np.median(np.abs(upper))), "maximum_absolute_pairwise_training_correlation": float(np.max(np.abs(upper)))},
    "limitations": [
        "The ETF universe contains current symbols only and is not point-in-time or survivorship-free.",
        "Adjusted closes are retrospective total-return proxies; the exercise is forecast MSE, not a portfolio or trading-cost study.",
        "Cross-sectional observations share dates and market shocks; no independent-row confidence interval is claimed.",
        "One validation interval selects lambda and one later interval evaluates it; results are descriptive for this history and feature family.",
        "The small feature set and omitted market-impact, fees, financing, taxes, and portfolio constraints preclude investment conclusions.",
    ],
}
(OUT / "market_regularization_metrics.json").write_text(json.dumps(result, indent=2) + "\n")

table = [r"\begin{tabular}{lrr}\toprule", r"Holdout model & MSE / training-mean baseline & Coefficient L2 norm \\", r"\midrule"]
table.append(f"Training-mean baseline & 1.0000 & --- " + r"\\")
table.append(f"OLS & {test_ols['mse']/test_baseline_mse:.4f} & {test_ols['coefficient_l2_norm']:.6f} " + r"\\")
table.append(f"Ridge ($\\lambda={selected_lambda:g}$) & {test_ridge['mse']/test_baseline_mse:.4f} & {test_ridge['coefficient_l2_norm']:.6f} " + r"\\")
table.append(r"\bottomrule\end{tabular}")
(OUT / "market_regularization_table.tex").write_text("\n".join(table) + "\n")

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5))
val_ratios = [validation_results[f"ridge_{value:g}"]["mse"] / validation_baseline_mse for value in LAMBDA_GRID]
axes[0].plot(LAMBDA_GRID, val_ratios, marker="o", color="#0072B2", lw=1.2, label="Ridge")
axes[0].axhline(validation_results["OLS"]["mse"] / validation_baseline_mse, color="#D55E00", ls="--", label="OLS")
axes[0].axhline(1.0, color="0.4", ls=":", label="Training-mean baseline")
axes[0].set_xscale("log")
axes[0].set_xlabel(r"Ridge penalty $\lambda$")
axes[0].set_ylabel("Validation MSE / training-mean baseline")
axes[0].set_title("Penalty selection")
axes[0].grid(alpha=.2)
axes[0].legend(frameon=False, fontsize=7)
hold_names = ["Mean", "OLS", f"Ridge λ={selected_lambda:g}"]
hold_values = [1.0, test_ols["mse"] / test_baseline_mse, test_ridge["mse"] / test_baseline_mse]
axes[1].bar(hold_names, hold_values, color=["0.55", "#D55E00", "#009E73"])
axes[1].axhline(1.0, color="0.35", lw=.9, ls=":")
axes[1].set_ylabel("Holdout MSE / training-mean baseline")
axes[1].set_title("One-time later-period evaluation")
axes[1].grid(axis="y", alpha=.2)
fig.tight_layout()
fig.savefig(OUT / "market_regularization.pdf", metadata={"CreationDate": None, "ModDate": None})
plt.close(fig)

manifest = {"experiment_id": result["experiment_id"], "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(), "input_snapshot": result["snapshot_id"], "inputs": {}, "outputs": {}}
for symbol, number in FILES.items():
    path = SNAPSHOT / f"{number}_yahoo_finance_yfinance_{symbol}.json"
    manifest["inputs"][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
manifest["inputs"][str(Path(__file__).relative_to(ROOT))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
for name in ("market_regularization_metrics.json", "market_regularization_table.tex", "market_regularization.pdf"):
    path = OUT / name
    manifest["outputs"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
(OUT / "market_regularization_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({"validation": result["validation"], "test": result["test"], "dependence": result["predictor_dependence"]}, indent=2))
