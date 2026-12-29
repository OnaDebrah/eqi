# Chapter 58 market illustration

## Experiment record

- **ID:** C58-MKT-GRAPH-01
- **Question:** Do features from structurally paired peers improve next-month equity return forecasts over own-history features?
- **Source:** Cached Yahoo Finance daily adjusted-close bars sampled monthly. The script makes no fresh provider request.
- **Assets:** GOOG/GOOGL, XOM/CVX, WMT/TGT, and JPM/BAC. SPY supplies market context.
- **Graph:** Undirected degree-one pairs chosen as transparent hypotheses: dual-class issuer, energy, retail, and banking pairs. A rewire control has the same degree but different pairings.
- **Own features:** 1/3/6/12-month log momentum and 3-month volatility; SPY 3-month momentum and volatility.
- **Graph features:** The paired peer's five asset-level features at each forecast origin.
- **Target:** Next-month adjusted-close log return.
- **Splits:** Training through 2013-12; validation 2014-01 through 2017-12; holdout 2018-01 through 2026-11. Feature and target scalers fit on training only; final fits use training plus validation.
- **Models:** Training-mean baseline; pooled own-feature ridge; structural-peer ridge; degree-preserving rewired-peer ridge. Penalty selected separately on validation from 0.001, 0.01, 0.1, 1, 10, 100.
- **Sample sizes:** 808 training rows; 384 validation rows; 856 holdout rows.

## Holdout results

| Model | MSE / training-mean MSE | R² | Mean monthly rank IC |
|---|---:|---:|---:|
| Training-mean baseline | 1.0000 | -0.0012 | Undefined |
| Pooled own-feature ridge | 1.0001 | -0.0013 | -0.0029 |
| Structural-graph ridge | 1.0001 | -0.0013 | 0.0305 |
| Rewired-graph ridge | 1.0001 | -0.0013 | -0.0189 |

The structural graph did not improve aggregate MSE. Its mean monthly rank IC was positive, but the cross-section contains only eight current stocks and no confidence interval is estimated. This is a descriptive result for one historical path, not evidence that the specified edges improve investment performance.

## Limitations

The eight symbols are current survivors, with no delisted names or point-in-time universe. The pair graph is fixed and its relationship dates, edge confidence, and historical membership are not reconstructed. The model is a transparent one-hop feature augmentation, not a learned GCN, GraphSAGE, or GAT. Adjusted prices are retrospective. There is no portfolio construction, turnover, taxes, financing, borrow, capacity, or market-impact analysis.

## Reproduction

From the repository root:

```sh
MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch58/run_market.py
```

The script writes metrics, input/output SHA-256 digests, a result table, and figures beneath `research/experiments/ch58/market/`. Raw bars remain in the local cached snapshot; the chapter reports aggregate results and charts.
