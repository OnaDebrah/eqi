"""Chronological tree-ensemble illustration on cached Yahoo monthly prices."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
SNAPSHOT = ROOT / "datasets/raw/market-pilot-20261212T162009Z"
OUT = Path(__file__).resolve().parent / "market"
sys.path.insert(0, str(ROOT / "evoquant/python"))
from evoquant.ml.trees import RegressionTree, RandomForest, GradientBoosting, spearman_ic

FILES = {"GOOG":"04", "GOOGL":"05", "XOM":"06", "CVX":"07", "WMT":"08", "TGT":"09", "JPM":"10", "BAC":"11"}
# SPY supplies a shared market context feature, not an additional prediction target.
SPY_FILE = "01"
TRAIN_END = pd.Timestamp("2014-12-31")
VAL_START = pd.Timestamp("2015-01-31")
VAL_END = pd.Timestamp("2018-12-31")
TEST_START = pd.Timestamp("2019-01-31")
SEED = 510051


def load_price(number: str, symbol: str) -> pd.Series:
    path = SNAPSHOT / f"{number}_yahoo_finance_yfinance_{symbol}.json"
    payload = json.loads(path.read_text())["payload"]["bars"]
    frame = pd.DataFrame(payload)
    dates = pd.to_datetime(frame["t"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    px = pd.to_numeric(frame["Adj Close"], errors="coerce")
    result = pd.Series(px.to_numpy(), index=dates, name=symbol).dropna()
    return result[~result.index.duplicated(keep="last")].sort_index()

prices = pd.concat({s: load_price(n, s) for s, n in FILES.items()}, axis=1, join="inner").dropna()
spy = load_price(SPY_FILE, "SPY").reindex(prices.index).ffill()
monthly = prices.resample("ME").last().dropna()
spy_monthly = spy.resample("ME").last().reindex(monthly.index).ffill()
# Exclude the incomplete final calendar month; label availability ends one month later.
monthly = monthly.loc[monthly.index < pd.Timestamp("2026-12-01")]
spy_monthly = spy_monthly.loc[monthly.index]
logp = np.log(monthly)
ret = logp.diff()
spy_logp = np.log(spy_monthly)
spy_ret = spy_logp.diff()
features = {}
for lag in (1, 3, 6, 12):
    features[f"own_momentum_{lag}m"] = logp.diff(lag).stack()
features["own_volatility_3m"] = ret.rolling(3).std().stack()
market_momentum = spy_logp.diff(3).reindex(logp.index)
market_volatility = spy_ret.rolling(3).std().reindex(logp.index)
features["market_momentum_3m"] = pd.DataFrame({a: market_momentum for a in logp.columns}).stack()
features["market_volatility_3m"] = pd.DataFrame({a: market_volatility for a in logp.columns}).stack()
Xdf = pd.concat(features, axis=1)
Xdf.index = Xdf.index.set_names(["date", "asset"])
y = ret.shift(-1).stack().rename("next_month_return")
y.index = y.index.set_names(["date", "asset"])
panel = Xdf.join(y, how="inner").replace([np.inf, -np.inf], np.nan).dropna()

feat_dates = panel.index.get_level_values("date")
train = feat_dates <= TRAIN_END
valid = (feat_dates >= VAL_START) & (feat_dates <= VAL_END)
final_train = feat_dates <= VAL_END
test = feat_dates >= TEST_START
X = panel[Xdf.columns].to_numpy(float)
yv = panel["next_month_return"].to_numpy(float)
Xtr, ytr = X[train], yv[train]
Xva, yva = X[valid], yv[valid]
Xfinal, yfinal = X[final_train], yv[final_train]
Xte, yte = X[test], yv[test]

def mse(a, b): return float(np.mean((a-b)**2))
def r2(a, b): return float(1 - np.sum((a-b)**2)/np.sum((a-a.mean())**2))
def pooled_ic(pred, mask):
    sub = panel.loc[mask]
    p = pd.Series(pred, index=panel.index[mask])
    vals=[]
    for d, group in sub.groupby(level="date"):
        vals.append(spearman_ic(group["next_month_return"].to_numpy(), p.loc[group.index].to_numpy()))
    return float(np.nanmean(vals))

def fit_ols(a,b):
    design=np.column_stack([np.ones(len(a)),a])
    return np.linalg.lstsq(design,b,rcond=None)[0]
def pred_ols(a, coef): return np.column_stack([np.ones(len(a)),a])@coef

val_base=np.full(len(yva), ytr.mean())
val_results={"Training-mean baseline":mse(yva,val_base)}
coef=fit_ols(Xtr,ytr); val_results["OLS"]=mse(yva,pred_ols(Xva,coef))
# Select single-tree depth by validation MSE, with shallowest depth breaking ties.
trees={}
for depth in (1,2,3,4,5):
    m=RegressionTree(max_depth=depth,min_samples_leaf=12,bins=32,seed=SEED).fit(Xtr,ytr)
    trees[depth]=m
    val_results[f"Tree depth {depth}"]=mse(yva,m.predict(Xva))
best_depth=min(trees,key=lambda d:(val_results[f"Tree depth {d}"],d))
# Ensemble capacities are specified before examining holdout outcomes.
forest=RandomForest(n_trees=80,max_depth=4,min_samples_leaf=12,bins=32,seed=SEED).fit(Xtr,ytr)
val_results["Random forest (80 trees)"]=mse(yva,forest.predict(Xva))
boost=GradientBoosting(n_trees=120,learning_rate=.05,max_depth=2,min_samples_leaf=12,bins=32,seed=SEED).fit(Xtr,ytr)
boost_grid=(25,50,80,120)
for k in boost_grid: val_results[f"Boosting ({k} trees)"]=mse(yva,boost.predict(Xva,n_trees=k))
best_boost=min(boost_grid,key=lambda k:(val_results[f"Boosting ({k} trees)"],k))

# Refit on train+validation, preserving choices made only on validation.
base_test=np.full(len(yte),yfinal.mean())
ols_final=fit_ols(Xfinal,yfinal)
tree_final=RegressionTree(max_depth=best_depth,min_samples_leaf=12,bins=32,seed=SEED).fit(Xfinal,yfinal)
forest_final=RandomForest(n_trees=80,max_depth=4,min_samples_leaf=12,bins=32,seed=SEED).fit(Xfinal,yfinal)
boost_final=GradientBoosting(n_trees=best_boost,learning_rate=.05,max_depth=2,min_samples_leaf=12,bins=32,seed=SEED).fit(Xfinal,yfinal)
preds={"Training-mean baseline":base_test,"OLS":pred_ols(Xte,ols_final),f"Tree depth {best_depth}":tree_final.predict(Xte),"Random forest (80 trees)":forest_final.predict(Xte),f"Boosting ({best_boost} trees)":boost_final.predict(Xte)}
results={}
for name, p in preds.items():
    results[name]={"mse":mse(yte,p),"mse_ratio_to_baseline":mse(yte,p)/mse(yte,base_test),"r2":r2(yte,p),"mean_monthly_cross_sectional_spearman_ic":pooled_ic(p,test)}

metrics={"experiment_id":"C51-MKT-TREES-01","status":"exploratory_chronological_market_data_illustration","source":"Cached Yahoo Finance daily adjusted-close bars sampled monthly","snapshot_id":"market-pilot-20261212T162009Z","universe":list(FILES),"universe_rule":"Eight current surviving US equity share symbols selected as four within-sector or share-class pairs; not point-in-time or survivorship-free.","sample":{"common_daily_start":str(prices.index[0].date()),"common_daily_end":str(prices.index[-1].date()),"training_feature_end":str(TRAIN_END.date()),"validation_feature_start":str(VAL_START.date()),"validation_feature_end":str(VAL_END.date()),"holdout_feature_start":str(TEST_START.date()),"holdout_feature_end":str(panel.index.get_level_values("date")[test].max().date()),"train_rows":int(train.sum()),"validation_rows":int(valid.sum()),"refit_rows":int(final_train.sum()),"holdout_rows":int(test.sum())},"features":list(Xdf.columns),"target":"next-month adjusted-close log return; month-end information predicts the following month","selection":{"tree_depth_grid":[1,2,3,4,5],"selected_tree_depth":best_depth,"boosting_tree_grid":list(boost_grid),"selected_boosting_trees":best_boost,"validation_mse":val_results,"selection_rule":"minimum validation MSE; shallower tree or fewer boosting trees breaks ties"},"holdout":results,"limitations":["Eight current symbols are a small selected universe, include paired share classes and omit delisted securities; results are not point-in-time or survivorship-free.","Adjusted closes are retrospective total-return proxies; vendor data can be corrected and historical adjusted values can change.","Asset-month rows share market dates and common shocks; no independent-row confidence interval is claimed.","One validation interval selects tree depth and boosting length; the holdout is descriptive and should not be repeatedly reused for redesign.","Forecast metrics only: no portfolio construction, transaction costs, financing, taxes, market impact, capacity or risk constraints."]}
OUT.mkdir(parents=True,exist_ok=True)
(OUT/"market_metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")

fig,ax=plt.subplots(figsize=(7.1,3.8))
names=list(val_results)
values=[val_results[k]/val_results["Training-mean baseline"] for k in names]
ax.bar(range(len(names)),values,color=["#777777" if "baseline" in n else "#0072B2" for n in names])
ax.axhline(1,color="#D55E00",ls="--",lw=1,label="Training-mean baseline")
ax.set_xticks(range(len(names)),names,rotation=35,ha="right")
ax.set_ylabel("2015–2018 validation MSE / baseline MSE")
ax.set_title("Validation only: select tree depth and boosting length")
ax.grid(axis="y",alpha=.2); ax.legend(frameon=False,fontsize=8); fig.tight_layout()
fig.savefig(OUT/"market_validation.pdf",metadata={"CreationDate":None,"ModDate":None});plt.close(fig)

fig,ax=plt.subplots(figsize=(6.3,3.6))
names=list(results); vals=[results[n]["mse_ratio_to_baseline"] for n in names]
ax.bar(range(len(names)),vals,color=["#777777","#0072B2","#E69F00","#009E73","#CC79A7"])
ax.axhline(1,color="#D55E00",ls="--",lw=1,label="Training-mean baseline")
ax.set_xticks(range(len(names)),names,rotation=25,ha="right")
ax.set_ylabel("2019–2026 holdout MSE / baseline MSE")
ax.set_title("Later-period forecast comparison")
ax.grid(axis="y",alpha=.2); ax.legend(frameon=False,fontsize=8); fig.tight_layout()
fig.savefig(OUT/"market_holdout.pdf",metadata={"CreationDate":None,"ModDate":None});plt.close(fig)

rows=[r"\begin{tabular}{lrrr}\toprule",r"Holdout model & MSE / mean baseline & $R^2$ & Mean monthly rank IC \\",r"\midrule"]
for n in names:
    q=results[n]; rows.append(f"{n} & {q['mse_ratio_to_baseline']:.3f} & {q['r2']:.3f} & {q['mean_monthly_cross_sectional_spearman_ic']:.3f} \\\\")
rows.append(r"\bottomrule\end{tabular}")
(OUT/"market_results_table.tex").write_text("\n".join(rows)+"\n")

manifest={"experiment_id":metrics["experiment_id"],"inputs":{},"outputs":{},"generated_at_utc":pd.Timestamp.now(tz="UTC").isoformat()}
for sym,num in {**FILES,"SPY":SPY_FILE}.items():
 p=SNAPSHOT/f"{num}_yahoo_finance_yfinance_{sym}.json";manifest["inputs"][str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
manifest["inputs"][str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
for n in ("market_metrics.json","market_validation.pdf","market_holdout.pdf","market_results_table.tex"):
 p=OUT/n;manifest["outputs"][n]=hashlib.sha256(p.read_bytes()).hexdigest()
(OUT/"market_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
print(json.dumps({"selected_tree_depth":best_depth,"selected_boosting_trees":best_boost,"validation_mse":val_results,"holdout":results,"sample":metrics["sample"]},indent=2))
