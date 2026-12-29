"""Chronological MLP-versus-ridge illustration using cached equity prices."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3]
SNAPSHOT=ROOT/"datasets/raw/market-pilot-20261212T162009Z"
OUT=Path(__file__).resolve().parent/"market"
FILES={"GOOG":"04","GOOGL":"05","XOM":"06","CVX":"07","WMT":"08","TGT":"09","JPM":"10","BAC":"11"}
SPY_FILE="01"
TRAIN_END=pd.Timestamp("2013-12-31");VAL_START=pd.Timestamp("2014-01-31");VAL_END=pd.Timestamp("2017-12-31");TEST_START=pd.Timestamp("2018-01-31")
SEED=550155;HIDDEN=16;DROPOUT=.10;WEIGHT_DECAY=2e-4;MAX_EPOCHS=80;PATIENCE=8;LAMBDA_GRID=(.001,.01,.1,1.,10.)

def load(sym,num):
 p=SNAPSHOT/f"{num}_yahoo_finance_yfinance_{sym}.json";bars=json.loads(p.read_text())["payload"]["bars"]
 f=pd.DataFrame(bars);idx=pd.to_datetime(f["t"],utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
 s=pd.Series(pd.to_numeric(f["Adj Close"],errors="coerce").to_numpy(),index=idx,name=sym).dropna()
 return s[~s.index.duplicated(keep="last")].sort_index()
prices=pd.concat({s:load(s,n) for s,n in FILES.items()},axis=1,join="inner").dropna()
spy=load("SPY",SPY_FILE).reindex(prices.index).ffill()
monthly=prices.resample("ME").last().dropna();spy_monthly=spy.resample("ME").last().reindex(monthly.index).ffill()
monthly=monthly.loc[monthly.index<pd.Timestamp("2026-12-01")];spy_monthly=spy_monthly.loc[monthly.index]
logp=np.log(monthly);logret=logp.diff();simple_ret=monthly.pct_change();spylog=np.log(spy_monthly);spyret=spylog.diff()
feature={}
for lag in (1,3,6,12):feature[f"own_momentum_{lag}m"]=logp.diff(lag).stack()
feature["own_volatility_3m"]=logret.rolling(3).std().stack()
for name,series in (("market_momentum_3m",spylog.diff(3)),("market_volatility_3m",spyret.rolling(3).std())):
 feature[name]=pd.DataFrame({a:series for a in logp.columns}).stack()
Xdf=pd.concat(feature,axis=1);Xdf.index=Xdf.index.set_names(["date","asset"])
y=simple_ret.shift(-1).stack().rename("next_month_simple_return");y.index=y.index.set_names(["date","asset"])
panel=Xdf.join(y,how="inner").replace([np.inf,-np.inf],np.nan).dropna()
dates=panel.index.get_level_values("date");train=dates<=TRAIN_END;valid=(dates>=VAL_START)&(dates<=VAL_END);final_train=dates<=VAL_END;test=dates>=TEST_START
X=panel[Xdf.columns].to_numpy(float);target=panel.next_month_simple_return.to_numpy(float)

def scale(Xtr,*others):
 mu=Xtr.mean(0);sd=Xtr.std(0,ddof=1);sd=np.where(sd<1e-10,1,sd)
 return [(a-mu)/sd for a in (Xtr,*others)],mu,sd
def ridge_fit(x,y,lam):
 a=np.column_stack([np.ones(len(x)),x]);pen=np.eye(a.shape[1])*lam;pen[0,0]=0
 coef=np.linalg.solve(a.T@a/len(y)+pen,a.T@y/len(y))
 return coef
def ridge_predict(x,b):return np.column_stack([np.ones(len(x)),x])@b
def mse(y,p):return float(np.mean((y-p)**2))
def init(rng,p,h):return [rng.normal(0,np.sqrt(2/p),(p,h)),np.zeros(h),rng.normal(0,np.sqrt(2/h),(h,1)),np.zeros(1)]
def mlp_pred(x,q):
 w,b,v,c=q;return (np.maximum(x@w+b,0)@v+c).ravel()
def train_mlp(x,y,seed,epochs=MAX_EPOCHS,xv=None,yv=None,early_stop=False):
 rng=np.random.default_rng(seed);q=init(rng,x.shape[1],HIDDEN);m=[np.zeros_like(z) for z in q];vv=[np.zeros_like(z) for z in q]
 best=None;bestloss=np.inf;best_epoch=epochs;patience=0;curve=[];step=0
 for epoch in range(1,epochs+1):
  order=rng.permutation(len(x))
  for start in range(0,len(x),64):
   ix=order[start:start+64];xb=x[ix];yb=y[ix,None];w,b,v,c=q;z=xb@w+b;h=np.maximum(z,0);mask=(rng.random(h.shape)>=DROPOUT)/(1-DROPOUT);hd=h*mask;e=hd@v+c-yb;do=2*e/len(ix)
   grads=[xb.T@((do@v.T)*mask*(z>0))+2*WEIGHT_DECAY*w,((do@v.T)*mask*(z>0)).sum(0),hd.T@do+2*WEIGHT_DECAY*v,do.sum(0)]
   step+=1
   for j,g in enumerate(grads):
    m[j]=.9*m[j]+.1*g;vv[j]=.999*vv[j]+.001*g*g
    q[j]-=.001*(m[j]/(1-.9**step))/(np.sqrt(vv[j]/(1-.999**step))+1e-8)
  if xv is not None:
   loss=mse(yv,mlp_pred(xv,q));curve.append(loss)
   if loss<bestloss-1e-10:bestloss=loss;best=[a.copy() for a in q];best_epoch=epoch;patience=0
   else:patience+=1
   if early_stop and patience>=PATIENCE:break
 if early_stop:return best,curve,best_epoch
 return q,curve,epochs

# Fit preprocessing and target scaling from training dates only.
(xtr_raw,xva_raw)= (X[train],X[valid]);(scaled,xmu,xsd)=scale(xtr_raw,xva_raw);xtr,xva=scaled
ymean=float(target[train].mean());yscale=float(target[train].std(ddof=1));yscale=max(yscale,1e-10)
ytr=(target[train]-ymean)/yscale;yva=(target[valid]-ymean)/yscale
ytest=target[test]
val_base=np.full(valid.sum(),ymean);ridge_candidates=[]
for lam in LAMBDA_GRID:
 b=ridge_fit(xtr,ytr,lam);p=ridge_predict(xva,b)*yscale+ymean
 ridge_candidates.append((mse(target[valid],p),lam,b))
ridge_val_mse,ridge_lam,ridge_b=min(ridge_candidates,key=lambda q:q[0])
q,mlp_curve,mlp_epochs=train_mlp(xtr,ytr,SEED,xv=xva,yv=yva,early_stop=True)
mlp_val=mse(target[valid],mlp_pred(xva,q)*yscale+ymean)
# Refit on training+validation using the validation-selected epoch and ridge penalty.
(xfinal,xtest),xmu_final,xsd_final=scale(X[final_train],X[test]);ymean_final=float(target[final_train].mean());yscale_final=float(target[final_train].std(ddof=1));yscale_final=max(yscale_final,1e-10)
yfinal=(target[final_train]-ymean_final)/yscale_final
ridge_b_final=ridge_fit(xfinal,yfinal,ridge_lam)
ridge_test=ridge_predict(xtest,ridge_b_final)*yscale_final+ymean_final
q_final,_,_=train_mlp(xfinal,yfinal,SEED+1,epochs=mlp_epochs)
mlp_test=mlp_pred(xtest,q_final)*yscale_final+ymean_final
base_test=np.full(test.sum(),ymean_final)

def r2(y,p):return float(1-np.sum((y-p)**2)/np.sum((y-y.mean())**2))
def mean_monthly_ic(mask,pred):
 sub=panel.loc[mask];s=pd.Series(pred,index=panel.index[mask]);vals=[]
 for _,g in sub.groupby(level="date"):
  a=g.next_month_simple_return.to_numpy();b=s.loc[g.index].to_numpy()
  if np.std(a)>0 and np.std(b)>0:vals.append(np.corrcoef(np.argsort(np.argsort(a)),np.argsort(np.argsort(b)))[0,1])
 return float(np.mean(vals)) if vals else None
models={"Training-mean baseline":base_test,"Ridge":ridge_test,"One-hidden-layer MLP":mlp_test}
base_mse=mse(ytest,base_test)
results={name:{"mse":mse(ytest,p),"mse_ratio_to_baseline":mse(ytest,p)/base_mse,"r2":r2(ytest,p),"mean_monthly_cross_sectional_rank_ic":mean_monthly_ic(test,p)} for name,p in models.items()}

metrics={"experiment_id":"C55-MKT-MLP-01","status":"exploratory_chronological_market_data_forecast_illustration","source":"Cached Yahoo Finance daily adjusted-close bars sampled monthly","snapshot_id":"market-pilot-20261212T162009Z","universe":list(FILES),"universe_rule":"Eight current surviving US equity share symbols; includes a dual-class pair and sector-linked pairs; not point-in-time or survivorship-free.","target":"following-month adjusted-close simple return","features":list(Xdf.columns),"sample":{"daily_start":str(prices.index[0].date()),"daily_end":str(prices.index[-1].date()),"training_feature_end":str(TRAIN_END.date()),"validation_start":str(VAL_START.date()),"validation_end":str(VAL_END.date()),"holdout_feature_start":str(TEST_START.date()),"holdout_feature_end":str(panel.index.get_level_values("date")[test].max().date()),"training_rows":int(train.sum()),"validation_rows":int(valid.sum()),"refit_rows":int(final_train.sum()),"holdout_rows":int(test.sum())},"protocol":{"architecture":f"{X.shape[1]} inputs, one 16-unit ReLU hidden layer, linear output","dropout":DROPOUT,"weight_decay":WEIGHT_DECAY,"optimizer":"Adam, learning rate 0.001, batch 64, early stopping on validation MSE, patience 8, max 80 epochs","ridge_lambda_grid":list(LAMBDA_GRID),"mlp_selected_epochs":mlp_epochs,"selected_ridge_lambda":ridge_lam,"preprocessing":"feature and target means/scales fit within the relevant training window","final_refit":"refit on training+validation using validation-selected MLP epoch and ridge lambda","portfolio":"none; forecast diagnostics only"},"validation":{"training_mean_mse":mse(target[valid],val_base),"ridge_mse":ridge_val_mse,"mlp_mse":mlp_val,"ridge_mse_ratio_to_mean":ridge_val_mse/mse(target[valid],val_base),"mlp_mse_ratio_to_mean":mlp_val/mse(target[valid],val_base)},"holdout":results,"limitations":["Eight current symbols are selected survivors and include paired companies; no point-in-time or delisted universe.","Cross-sectional rows share market dates and shocks; no independent-row confidence interval is claimed.","MLP, ridge and training-mean are fit to one historical path; validation and holdout are single periods.","No portfolio construction, turnover, financing, borrow, taxes, impact, capacity or utility measure.","Adjusted prices are retrospective, and there is no point-in-time fundamental or macro panel.","This example is descriptive and does not establish a market forecasting advantage for neural networks."]}
OUT.mkdir(parents=True,exist_ok=True);(OUT/"market_metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")

fig,ax=plt.subplots(figsize=(6.3,3.8));epochs=np.arange(1,len(mlp_curve)+1)
ax.plot(epochs,np.array(mlp_curve)*yscale**2,label="MLP validation MSE",color="#0072B2",lw=1.2)
ax.axhline(mse(target[valid],val_base),color="#555555",ls=":",label="Training-mean baseline")
ax.axhline(ridge_val_mse,color="#009E73",ls="--",label=f"Ridge selected on validation ($\\lambda={ridge_lam:g}$)")
ax.axvline(mlp_epochs,color="#D55E00",ls="-.",lw=.8,label=f"Selected epoch {mlp_epochs}")
ax.set_xlabel("MLP epoch");ax.set_ylabel("2014–2017 validation MSE");ax.set_title("Validation early stopping");ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=7);fig.tight_layout()
fig.savefig(OUT/"market_validation.pdf",metadata={"CreationDate":None,"ModDate":None});plt.close(fig)
fig,ax=plt.subplots(figsize=(5.8,3.8));names=list(results);vals=[results[n]["mse_ratio_to_baseline"] for n in names]
labels=["Training-mean\nbaseline","Ridge","One-hidden-layer\nMLP"]
ax.bar(labels,vals,color=["#777777","#009E73","#0072B2"]);ax.axhline(1,color="#D55E00",ls="--",lw=.9)
ax.set_ylabel("Holdout MSE / baseline MSE");ax.set_title("Forecast comparison");ax.tick_params(axis="x",rotation=0);ax.grid(axis="y",alpha=.2);fig.tight_layout()
fig.savefig(OUT/"market_holdout.pdf",metadata={"CreationDate":None,"ModDate":None});plt.close(fig)
rows=[r"\begin{tabular}{lrrr}\toprule",r"Holdout model & MSE / mean baseline & $R^2$ & Mean monthly rank IC \\",r"\midrule"]
for name,r in results.items():
 ic=r["mean_monthly_cross_sectional_rank_ic"]
 ic_text=f"{ic:.3f}" if ic is not None else r"\textemdash"
 rows.append(f"{name} & {r['mse_ratio_to_baseline']:.3f} & {r['r2']:.3f} & {ic_text} " + r"\\")
rows.append(r"\bottomrule\end{tabular}");(OUT/"market_results_table.tex").write_text("\n".join(rows)+"\n")
manifest={"experiment_id":metrics["experiment_id"],"inputs":{},"outputs":{},"generated_at_utc":pd.Timestamp.now(tz="UTC").isoformat()}
for sym,num in FILES.items():
 p=SNAPSHOT/f"{num}_yahoo_finance_yfinance_{sym}.json";manifest["inputs"][str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
p=SNAPSHOT/f"{SPY_FILE}_yahoo_finance_yfinance_SPY.json";manifest["inputs"][str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
manifest["inputs"][str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
for n in ("market_metrics.json","market_validation.pdf","market_holdout.pdf","market_results_table.tex"):
 p=OUT/n;manifest["outputs"][n]=hashlib.sha256(p.read_bytes()).hexdigest()
(OUT/"market_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
print(json.dumps({"selected_ridge_lambda":ridge_lam,"selected_mlp_epochs":mlp_epochs,"validation":metrics["validation"],"holdout":results,"sample":metrics["sample"]},indent=2))
