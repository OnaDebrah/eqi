# Chapter 66: ETF forecast and federated optimization illustration

Experiment: `C66-MKT-FED-01`, with an explicitly post-execution stability follow-up recorded in `research/experiments/ch66/market_manifest.json`.

## Data and design

The experiment uses cached Yahoo Finance adjusted-close bars for SPY, QQQ, IWM, EFA, EEM, TLT, IEF, LQD, GLD, VNQ, and DBC. Monthly prices are aligned across all eleven current ETF products. Five information-at-time-t features predict the following month's adjusted return. Training decisions end in December 2015; 2016–2019 is diagnostic only; the locked holdout runs from January 2020 through November 2026 decisions. The last target extends into December 2026, whose price observation was partial at retrieval.

It compares an asset-specific historical mean, pooled OLS, per-asset OLS, and FedAvg over the same shared linear squared-error objective. The initial registered FedAvg learning rate of 0.05 diverged on training data. That failure is preserved. The exploratory follow-up derives one conservative step size from a trace upper bound using training rows only; it is not a confirmatory result and does not use holdout scores to tune the step.

## Results

| Method | Holdout MSE | RMSE | MAE | Directional accuracy |
| --- | ---: | ---: | ---: | ---: |
| Historical mean | 0.002470 | 0.049701 | 0.037937 | 55.8% |
| Pooled OLS | 0.002481 | 0.049810 | 0.037704 | 54.1% |
| Stable-step FedAvg | 0.002481 | 0.049806 | 0.037712 | 54.3% |
| Local OLS | 0.002579 | 0.050787 | 0.038496 | 52.7% |

The paired six-month moving-block bootstrap interval for FedAvg minus pooled OLS MSE is approximately [-0.0000045, 0.0000033], spanning zero. FedAvg and pooled OLS are close for this shared objective; the historical mean is marginally better in MSE. This is a forecast comparison, not a portfolio backtest.

Under scalar-only accounting, 100 rounds, 11 clients, and 6 parameters produce 13,200 FedAvg parameter scalars exchanged in both directions. A single centralized transfer of the training features and targets is 7,062 scalars. This omits bytes, encryption, metadata, retries, latency, and energy. The public data imply no privacy protection; secure aggregation and differential privacy are not evaluated. Current-product selection, retrospective data, and no transaction/execution model further limit inference.

## Reproduction

From the repository root, run:

```bash
python3 research/experiments/ch66/run_market_fedavg.py
```

The script uses Python's standard library and cached JSON histories. It writes aggregate metrics and LaTeX table/figure sources under `research/experiments/ch66/`; it does not export raw price rows. The synthetic study remains independently reproducible with `python3 research/experiments/ch66/run_federated.py`.
