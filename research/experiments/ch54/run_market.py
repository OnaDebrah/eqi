"""Market illustration of equal-vote ensembles and logistic meta-labelling."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3]
SNAPSHOT=ROOT/"datasets/raw/market-pilot-20261212T152702Z"
OUT=Path(__file__).resolve().parent/"market"
FILES={"SPY":"01","QQQ":"02","IWM":"03","EFA":"04","EEM":"05","TLT":"06","IEF":"07","LQD":"08","GLD":"09","VNQ":"10","DBC":"11"}
TRAIN_END=pd.Timestamp("2013-12-31"); VAL_START=pd.Timestamp("2014-01-31"); VAL_END=pd.Timestamp("2017-12-31"); TEST_START=pd.Timestamp("2018-01-31")
SEED=540054; L2=1.0; TARGET_COVERAGE=.5; COST_PER_TURNOVER=.001

def load(sym,num):
 p=SNAPSHOT/f"{num}_yahoo_finance_yfinance_{sym}.json"; bars=json.loads(p.read_text())["payload"]["bars"]
 f=pd.DataFrame(bars); idx=pd.to_datetime(f["t"],utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
 s=pd.Series(pd.to_numeric(f["Adj Close"],errors="coerce").to_numpy(),index=idx,name=sym).dropna()
 return s[~s.index.duplicated(keep="last")].sort_index()
prices=pd.concat({s:load(s,n) for s,n in FILES.items()},axis=1,join="inner").dropna()
monthly=np.log(prices.resample("ME").last().dropna())
monthly=monthly.loc[monthly.index<pd.Timestamp("2026-12-01")]
returns=monthly.diff()
simple_returns=monthly.pct_change()
feature={}
for lag in (1,3,6,12): feature[f"momentum_{lag}m"]=monthly.diff(lag).stack()
feature["volatility_3m"]=returns.rolling(3).std().stack()
Xdf=pd.concat(feature,axis=1);Xdf.index=Xdf.index.set_names(["date","asset"])
y=simple_returns.shift(-1).stack().rename("next_month_simple_return");y.index=y.index.set_names(["date","asset"])
panel=Xdf.join(y,how="inner").replace([np.inf,-np.inf],np.nan).dropna()
# Mechanical primary side: six-month momentum sign. Equal-vote ensemble combines 1/3/6-month sides.
sides=np.sign(panel["momentum_6m"].to_numpy())
ensemble_votes=np.sign(panel[["momentum_1m","momentum_3m","momentum_6m"]].to_numpy())
ensemble_score=ensemble_votes.mean(axis=1)
ensemble_side=np.sign(ensemble_score)
metaX=np.column_stack([np.abs(panel.momentum_6m.to_numpy()),panel.volatility_3m.to_numpy(),panel.momentum_1m.to_numpy(),panel.momentum_3m.to_numpy(),panel.momentum_12m.to_numpy(),ensemble_score])
label=(sides*panel.next_month_simple_return.to_numpy()>0).astype(float)
dates=panel.index.get_level_values("date")
train=dates<=TRAIN_END;valid=(dates>=VAL_START)&(dates<=VAL_END);final_train=dates<=VAL_END;test=dates>=TEST_START


def standardize(Xtr,*others):
 mu=Xtr.mean(0);sd=Xtr.std(0,ddof=1);sd=np.where(sd<1e-10,1,sd)
 return [(a-mu)/sd for a in (Xtr,*others)],mu,sd

def fit_logistic(X,y,lam=L2,steps=5000,lr=.15):
 X=np.column_stack([np.ones(len(X)),X]);w=np.zeros(X.shape[1]);pen=np.ones(len(w));pen[0]=0
 for _ in range(steps):
  z=np.clip(X@w,-30,30);p=1/(1+np.exp(-z))
  grad=X.T@(p-y)/len(y)+lam*pen*w
  w-=lr*grad
 return w

def prob(X,w):
 X=np.column_stack([np.ones(len(X)),X]);z=np.clip(X@w,-30,30);return 1/(1+np.exp(-z))

sc,(mu,sd)=None,(None,None)
scaled,mu,sd=standardize(metaX[train],metaX[valid]);xtr,xva=scaled
w0=fit_logistic(xtr,label[train]);pva=prob(xva,w0)
# Choose the threshold from validation scores only to target 50% coverage; do not optimize outcomes.
THRESHOLD=float(np.quantile(pva,1-TARGET_COVERAGE))
val_selected=pva>=THRESHOLD

def refit_prob():
 scaled,mu,sd=standardize(metaX[final_train],metaX[test]);xf,xt=scaled
 w=fit_logistic(xf,label[final_train]);return prob(xt,w)
p_test=refit_prob(); meta_take=p_test>=THRESHOLD

# Portfolio units are equal per active asset; all positions are known at month end.
idx_test=panel.index[test]; returns_test=panel.next_month_simple_return.to_numpy()[test]
primary_test=sides[test]; ensemble_test=ensemble_side[test]
positions={"Primary 6-month side":primary_test,"Equal-vote 1/3/6-month ensemble":ensemble_test,"Meta-filtered primary":primary_test*meta_take.astype(float)}
asset_count=len(FILES)

def portfolio_metrics(pos,name):
 frame=pd.DataFrame({"position":pos,"ret":returns_test},index=idx_test)
 monthly_gross=frame.groupby(level="date").apply(lambda g:float(np.mean(g.position*g.ret)),include_groups=False)
 pos_grid=frame.position.unstack("asset").reindex(columns=list(FILES)).fillna(0)
 turnover=pos_grid.diff().abs().sum(axis=1)/asset_count
 turnover.iloc[0]=np.abs(pos_grid.iloc[0]).sum()/asset_count
 cost=turnover*COST_PER_TURNOVER
 net=monthly_gross-cost
 wealth=(1+net).cumprod()
 dd=wealth/wealth.cummax()-1
 vol=float(net.std(ddof=1)*np.sqrt(12)); ann_return=float(wealth.iloc[-1]**(12/len(net))-1)
 sharpe=float(net.mean()/net.std(ddof=1)*np.sqrt(12)) if net.std(ddof=1)>0 else 0.
 return {"months":int(len(net)),"annualized_return_net":ann_return,"annualized_volatility_net":vol,"sharpe_net":sharpe,"max_drawdown_net":float(dd.min()),"mean_monthly_turnover_one_way":float(turnover.mean()),"annualized_turnover_one_way":float(turnover.mean()*12),"cumulative_wealth_net":float(wealth.iloc[-1]),"monthly_net_returns":net,"monthly_gross_returns":monthly_gross,"positions":pos_grid}

perf={k:portfolio_metrics(v,k) for k,v in positions.items()}

def trade_stats(mask,probabilities=None):
 true=label[mask].astype(bool)
 if probabilities is None: take=np.ones(mask.sum(),dtype=bool)
 else: take=probabilities>=THRESHOLD
 return {"candidate_trades":int(mask.sum()),"accepted_trades":int(take.sum()),"coverage":float(take.mean()),"primary_success_rate_all":float(true.mean()),"primary_success_rate_accepted":float(true[take].mean()) if take.any() else None,"mean_acceptance_score":float(probabilities.mean()) if probabilities is not None else None}
val_stats=trade_stats(valid,pva);test_stats=trade_stats(test,p_test)
# Performance table without serial-row confidence claims.
metrics={"experiment_id":"C54-MKT-ENSEMBLE-01","status":"exploratory_chronological_ensemble_and_meta_label_illustration","source":"Cached Yahoo Finance daily adjusted-close bars sampled monthly","snapshot_id":"market-pilot-20261212T152702Z","universe":list(FILES),"universe_rule":"Eleven current ETF symbols with differing inceptions; not point-in-time or survivorship-free.","target":"following-month adjusted-close simple return for each ETF; meta-label is whether six-month momentum side has positive signed return","primary_signal":"sign of trailing six-month own-ETF log momentum","ensemble":"equal vote over signs of 1-, 3- and 6-month momentum; ties are flat","meta_features":["absolute 6-month momentum","3-month volatility","1-month momentum","3-month momentum","12-month momentum","mean direction vote across 1/3/6-month momentum"],"sample":{"daily_start":str(prices.index[0].date()),"daily_end":str(prices.index[-1].date()),"training_feature_end":str(TRAIN_END.date()),"validation_start":str(VAL_START.date()),"validation_end":str(VAL_END.date()),"holdout_feature_start":str(TEST_START.date()),"holdout_feature_end":str(panel.index.get_level_values("date")[test].max().date()),"training_rows":int(train.sum()),"validation_rows":int(valid.sum()),"refit_rows":int(final_train.sum()),"holdout_rows":int(test.sum())},"protocol":{"meta_model":"L2 logistic regression, fixed lambda=1, gradient descent; standardized features using training-only means/scales","validation_threshold":THRESHOLD,"target_validation_coverage":TARGET_COVERAGE,"threshold_rule":"validation score quantile chosen for 50% coverage without using outcome labels; frozen before holdout","final_refit":"training plus validation labels; applied to later test features","portfolio":"equal notional per asset / 11, monthly rebalance; cash for flat/filter-rejected assets","cost_scenario":"10 bp per unit one-way turnover; illustrative assumption, not measured execution cost"},"meta_label_validation":val_stats,"meta_label_holdout":test_stats,"holdout_portfolios":{n:{k:v for k,v in r.items() if k not in ("monthly_net_returns","monthly_gross_returns","positions")} for n,r in perf.items()},"limitations":["Current ETF symbols and differing inception dates do not form a point-in-time or survivorship-free universe.","Rows share dates and markets; monthly returns and rolling features are dependent; no iid confidence intervals are reported.","The primary is a simple momentum rule and the meta-model is a small illustrative logistic fit, not a fully nested production pipeline.","Ten basis points per unit turnover is a scenario, not an observed fill cost; borrowing, financing, taxes, capacity and market impact are omitted.","Adjusted closes are retrospective; no probability calibration or independent regime episodes are assessed.","Results describe this fixed rule and feature family; they do not establish persistent alpha or superiority of meta-labelling."]}
OUT.mkdir(parents=True,exist_ok=True)
(OUT/"market_metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")

fig,ax=plt.subplots(figsize=(7.1,4.0))
for name,r in perf.items():
 wealth=(1+r["monthly_net_returns"]).cumprod();ax.plot(wealth.index,wealth.values,label=name,lw=1.2)
ax.set_ylabel("Compounded net wealth (start = 1)");ax.set_xlabel("Holdout feature month")
ax.set_title("Fixed ensemble and meta-filter comparison; 10 bp turnover scenario")
ax.legend(frameon=False,fontsize=7);ax.grid(alpha=.2);fig.tight_layout()
fig.savefig(OUT/"market_wealth.pdf",metadata={"CreationDate":None,"ModDate":None});plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(7.2,3.5))
for ax,split,stats,title in ((axes[0],"validation",val_stats,"Validation: 2014–2017"),(axes[1],"holdout",test_stats,"Holdout: 2018–2026")):
 ax.bar(["All primary\ntrades","Meta accepted"],[stats["primary_success_rate_all"],stats["primary_success_rate_accepted"] or 0],color=["#777777","#009E73"])
 ax.set_ylim(0,1);ax.axhline(.5,color="#D55E00",ls="--",lw=.9);ax.set_title(title);ax.set_ylabel("Primary-side success rate")
 ax.text(0,stats["primary_success_rate_all"]+.025,f"n={stats['candidate_trades']}",ha="center",fontsize=7)
 ax.text(1,(stats["primary_success_rate_accepted"] or 0)+.025,f"n={stats['accepted_trades']}",ha="center",fontsize=7)
 ax.grid(axis="y",alpha=.2)
fig.tight_layout();fig.savefig(OUT/"market_meta_selection.pdf",metadata={"CreationDate":None,"ModDate":None});plt.close(fig)

rows=[r"\begin{tabular}{lrrrr}\toprule",r"Holdout portfolio & Ann. return (\%) & Ann. vol. (\%) & Sharpe & Max drawdown (\%) \\",r"\midrule"]
for name,r in perf.items(): rows.append(f"{name} & {100*r['annualized_return_net']:.1f} & {100*r['annualized_volatility_net']:.1f} & {r['sharpe_net']:.2f} & {100*r['max_drawdown_net']:.1f} " + r"\\")
rows.append(r"\bottomrule\end{tabular}")
(OUT/"market_portfolio_table.tex").write_text("\n".join(rows)+"\n")
manifest={"experiment_id":metrics["experiment_id"],"inputs":{},"outputs":{},"generated_at_utc":pd.Timestamp.now(tz="UTC").isoformat()}
for sym,num in FILES.items():
 p=SNAPSHOT/f"{num}_yahoo_finance_yfinance_{sym}.json";manifest["inputs"][str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
manifest["inputs"][str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
for n in ("market_metrics.json","market_wealth.pdf","market_meta_selection.pdf","market_portfolio_table.tex"):
 p=OUT/n;manifest["outputs"][n]=hashlib.sha256(p.read_bytes()).hexdigest()
(OUT/"market_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
print(json.dumps({"validation_meta":val_stats,"holdout_meta":test_stats,"portfolios":metrics["holdout_portfolios"],"dates":metrics["sample"]},indent=2))
