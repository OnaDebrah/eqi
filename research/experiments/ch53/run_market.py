"""Frozen two-cluster market-state illustration on cached Yahoo ETF histories."""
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
TRAIN_END=pd.Period("2014-12","M")
HOLDOUT_START=pd.Period("2015-01","M")
K=2; SEED=530053; WINDOW=63

def load(sym,num):
 p=SNAPSHOT/f"{num}_yahoo_finance_yfinance_{sym}.json"
 bars=json.loads(p.read_text())["payload"]["bars"]
 f=pd.DataFrame(bars)
 idx=pd.to_datetime(f["t"],utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
 s=pd.Series(pd.to_numeric(f["Adj Close"],errors="coerce").to_numpy(),index=idx,name=sym).dropna()
 return s[~s.index.duplicated(keep="last")].sort_index()

prices=pd.concat({s:load(s,n) for s,n in FILES.items()},axis=1,join="inner").dropna()
returns=np.log(prices).diff().dropna()
periods=returns.index.to_period("M")

def avg_corr(x):
 c=np.corrcoef(x,rowvar=False)
 vals=c[np.triu_indices_from(c,k=1)]
 return float(np.nanmean(vals))

rows=[]
month_periods=periods.unique().sort_values()
for p in month_periods:
 loc=np.flatnonzero(periods==p)
 if not len(loc): continue
 end=int(loc[-1]); start=end-WINDOW+1
 if start<0: continue
 block=returns.iloc[start:end+1].to_numpy(float)
 if not np.isfinite(block).all(): continue
 spy_vol=float(np.std(block[:,0],ddof=1)*np.sqrt(252))
 mean_corr=avg_corr(block)
 cs_disp=float(np.mean(np.std(block,axis=1,ddof=1))*np.sqrt(252))
 nextp=p+1
 next_block=returns.loc[periods==nextp].to_numpy(float)
 # Require a full calendar month of observed daily returns; December 2026 is partial.
 if len(next_block)<15: continue
 future_vol=float(np.std(next_block[:,0],ddof=1)*np.sqrt(252))
 future_corr=avg_corr(next_block)
 rows.append({"period":p,"spy_vol_63d":spy_vol,"mean_pairwise_corr_63d":mean_corr,"cross_asset_dispersion_63d":cs_disp,"next_month_spy_vol":future_vol,"next_month_mean_pairwise_corr":future_corr,"daily_obs_next_month":len(next_block)})
data=pd.DataFrame(rows).set_index("period").sort_index()
feature_cols=["spy_vol_63d","mean_pairwise_corr_63d","cross_asset_dispersion_63d"]
train_mask=data.index<=TRAIN_END
hold_mask=data.index>=HOLDOUT_START
if train_mask.sum()<30 or hold_mask.sum()<30: raise RuntimeError("insufficient train or holdout history")
X=data[feature_cols].to_numpy(float)
mu=X[train_mask].mean(axis=0); scale=X[train_mask].std(axis=0,ddof=1); scale=np.where(scale<1e-10,1,scale)
Z=(X-mu)/scale
Ztrain=Z[train_mask]

def fit_kmeans(x,k,seed,restarts=50,max_iter=300):
 rng=np.random.default_rng(seed); best=None
 for _ in range(restarts):
  centers=x[rng.choice(len(x),size=k,replace=False)].copy()
  for iteration in range(max_iter):
   d=((x[:,None,:]-centers[None,:,:])**2).sum(axis=2)
   lab=d.argmin(axis=1)
   new=np.array([x[lab==j].mean(axis=0) if np.any(lab==j) else x[rng.integers(len(x))] for j in range(k)])
   if np.allclose(new,centers,atol=1e-9,rtol=0): centers=new; break
   centers=new
  d=((x[:,None,:]-centers[None,:,:])**2).sum(axis=2); lab=d.argmin(axis=1); loss=float(d[np.arange(len(x)),lab].sum())
  if best is None or loss<best[0]: best=(loss,lab.copy(),centers.copy(),iteration+1)
 return best

objective,train_lab,centers,n_iter=fit_kmeans(Ztrain,K,SEED)
# Clusters are aligned by training-only standardized vol+corr profile; names are descriptive.
risk_index=int(np.argmax(centers[:,0]))
low_index=1-risk_index
all_lab=((Z[:,None,:]-centers[None,:,:])**2).sum(axis=2).argmin(axis=1)
data["cluster"]=all_lab
data["state"]=np.where(all_lab==risk_index,"higher training-volatility centroid","lower training-volatility centroid")

train_data=data.loc[train_mask]; hold=data.loc[hold_mask]
summary={"training":{},"holdout":{}}
for period,frame in (("training",train_data),("holdout",hold)):
 for state,g in frame.groupby("state",sort=False):
  stats={"months":int(len(g)),"occupancy":float(len(g)/len(frame)),"mean_current_spy_vol":float(g.spy_vol_63d.mean()),"mean_current_pairwise_corr":float(g.mean_pairwise_corr_63d.mean())}
  if period=="holdout":
   stats.update({"mean_next_month_spy_vol":float(g.next_month_spy_vol.mean()),"median_next_month_spy_vol":float(g.next_month_spy_vol.median()),"mean_next_month_pairwise_corr":float(g.next_month_mean_pairwise_corr.mean())})
  summary[period][state]=stats

transition_rate=float(np.mean(hold.cluster.to_numpy()[1:]!=hold.cluster.to_numpy()[:-1]))
metrics={"experiment_id":"C53-MKT-REGIME-01","status":"exploratory_frozen_kmeans_market_state_illustration","source":"Cached Yahoo Finance daily adjusted-close bars converted to log returns","snapshot_id":"market-pilot-20261212T152702Z","universe":list(FILES),"universe_rule":"Eleven current ETF symbols; cross-asset risk proxies with differing inception dates, not point-in-time or survivorship-free.","observation_unit":"calendar month; trailing 63 common trading-session returns per feature row","features":feature_cols,"feature_definitions":{"spy_vol_63d":"annualized standard deviation of trailing 63 daily SPY log returns","mean_pairwise_corr_63d":"mean off-diagonal correlation of trailing 63 daily returns across the 11 ETFs","cross_asset_dispersion_63d":"annualized mean daily cross-sectional standard deviation across ETF returns over the same window"},"outcomes":{"next_month_spy_vol":"annualized realized SPY volatility over the following complete calendar month","next_month_mean_pairwise_corr":"mean off-diagonal correlation across ETFs during following complete calendar month"},"sample":{"daily_start":str(prices.index[0].date()),"daily_end":str(prices.index[-1].date()),"training_end":str(TRAIN_END),"holdout_start":str(HOLDOUT_START),"holdout_end":str(hold.index.max()),"training_months":int(len(train_data)),"holdout_months":int(len(hold)),"holdout_high_profile_months":int((hold.cluster==risk_index).sum()),"higher_volatility_holdout_months":[str(x) for x in hold.index[hold.cluster==risk_index]],"holdout_cluster_transition_rate":transition_rate},"method":{"algorithm":"k-means with Euclidean distance, 50 random starts, max 300 iterations","k":K,"seed":SEED,"scaling":"training-only mean and sample standard deviation","fit":"training period through 2014-12; centers frozen for 2015 onward","state_naming":"the cluster with the higher training-only standardized SPY-volatility centroid is called higher-volatility; cluster identifiers are otherwise arbitrary","training_objective_sse":objective,"iterations_best_restart":n_iter},"state_summary":summary,"limitations":["The cluster count is fixed at two for illustration, not selected as a discovered true regime.","State names summarize training feature centroids; they do not assert latent or causal economic regimes.","Only adjusted prices are used; no order-book liquidity, macroeconomic series, or point-in-time universe is included.","Current ETF symbols with differing inception dates create selection and survivorship limitations.","Monthly observations and rolling windows overlap; state occupancy and forward summaries are dependent; no iid confidence intervals are reported.","No policy, net strategy return, trading cost, or incremental utility test is performed."]}
OUT.mkdir(parents=True,exist_ok=True)
(OUT/"market_metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")

# Feature-space scatter, with centroids from training only and holdout assignments frozen.
fig,ax=plt.subplots(figsize=(6.2,4.0))
colors={low_index:"#0072B2",risk_index:"#D55E00"}
for idx,label in ((low_index,"Lower training risk profile"),(risk_index,"Higher training risk profile")):
 g=data[data.cluster==idx]
 ax.scatter(g.spy_vol_63d,g.mean_pairwise_corr_63d,c=colors[idx],s=18,alpha=.72,label=label,edgecolors="none")
ctr=centers*scale+mu
ax.scatter(ctr[:,0],ctr[:,1],marker="X",s=120,c=[colors[i] for i in range(K)],edgecolor="black",linewidth=.6,label="Training centroids")
ax.set_xlabel("Trailing 63-session SPY annualized volatility")
ax.set_ylabel("Trailing 63-session mean pairwise ETF correlation")
ax.set_title("Frozen two-cluster representation")
ax.legend(frameon=False,fontsize=7);ax.grid(alpha=.18);fig.tight_layout()
fig.savefig(OUT/"market_cluster_scatter.pdf",metadata={"CreationDate":None,"ModDate":None});plt.close(fig)

fig,axes=plt.subplots(2,1,figsize=(7.1,4.8),sharex=True)
for idx,label in ((low_index,"Lower training-volatility centroid"),(risk_index,"Higher training-volatility centroid")):
 g=hold[hold.cluster==idx]
 axes[0].scatter(g.index.to_timestamp(),g.next_month_spy_vol,s=17,alpha=.75,c=colors[idx],label=label)
 axes[1].scatter(g.index.to_timestamp(),g.next_month_mean_pairwise_corr,s=17,alpha=.75,c=colors[idx],label=label)
axes[0].set_ylabel("Following-month SPY volatility")
axes[1].set_ylabel("Following-month mean correlation")
axes[1].set_xlabel("Feature month (state assigned at month end)")
axes[0].set_title("Holdout outcomes by frozen feature-space assignment")
axes[0].legend(frameon=False,ncol=2,fontsize=8);axes[1].legend(frameon=False,ncol=2,fontsize=8)
for ax in axes: ax.grid(alpha=.18)
fig.tight_layout();fig.savefig(OUT/"market_forward_outcomes.pdf",metadata={"CreationDate":None,"ModDate":None});plt.close(fig)

state_names={low_index:"Lower-volatility centroid",risk_index:"Higher-volatility centroid"}
rows=[r"\begin{tabular}{lrrrr}\toprule",r"Frozen state & Months & Occupancy & Next-month SPY vol. & Next-month mean corr. \\",r"\midrule"]
for idx in (low_index,risk_index):
 g=hold[hold.cluster==idx]; rows.append(f"{state_names[idx]} & {len(g)} & {len(g)/len(hold):.3f} & {g.next_month_spy_vol.mean():.3f} & {g.next_month_mean_pairwise_corr.mean():.3f} " + r"\\")
rows.append(r"\bottomrule\end{tabular}")
(OUT/"market_state_table.tex").write_text("\n".join(rows)+"\n")
manifest={"experiment_id":metrics["experiment_id"],"inputs":{},"outputs":{},"generated_at_utc":pd.Timestamp.now(tz="UTC").isoformat()}
for sym,num in FILES.items():
 p=SNAPSHOT/f"{num}_yahoo_finance_yfinance_{sym}.json";manifest["inputs"][str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
manifest["inputs"][str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
for n in ("market_metrics.json","market_cluster_scatter.pdf","market_forward_outcomes.pdf","market_state_table.tex"):
 p=OUT/n;manifest["outputs"][n]=hashlib.sha256(p.read_bytes()).hexdigest()
(OUT/"market_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
print(json.dumps({"training_months":len(train_data),"holdout_months":len(hold),"higher_cluster_index":risk_index,"training_centroids_raw":ctr.tolist(),"by_period_and_state":summary,"transition_rate":transition_rate},indent=2))
