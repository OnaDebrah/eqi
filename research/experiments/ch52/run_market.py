"""Chronological linear and RFF-SVM direction illustration on cached ETF data."""
from __future__ import annotations
import hashlib, json, math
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
C_GRID=(0.1,1.0,10.0)
SEED=520052
TRAIN_END=pd.Timestamp("2014-12-31")
VAL_START=pd.Timestamp("2015-01-31")
VAL_END=pd.Timestamp("2018-12-31")
TEST_START=pd.Timestamp("2019-01-31")
RFF_COUNT=128
EPOCHS=60

def load(sym,num):
 p=SNAPSHOT/f"{num}_yahoo_finance_yfinance_{sym}.json"
 bars=json.loads(p.read_text())["payload"]["bars"]
 f=pd.DataFrame(bars)
 idx=pd.to_datetime(f["t"],utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
 s=pd.Series(pd.to_numeric(f["Adj Close"],errors="coerce").to_numpy(),index=idx,name=sym).dropna()
 return s[~s.index.duplicated(keep="last")].sort_index()

prices=pd.concat({s:load(s,n) for s,n in FILES.items()},axis=1,join="inner").dropna()
monthly=prices.resample("ME").last().dropna()
monthly=monthly.loc[monthly.index<pd.Timestamp("2026-12-01")]
logp=np.log(monthly); ret=logp.diff()
feature_series={}
for lag in (1,3,6,12): feature_series[f"momentum_{lag}m"]=logp.diff(lag).stack()
feature_series["volatility_3m"]=ret.rolling(3).std().stack()
Xdf=pd.concat(feature_series,axis=1); Xdf.index=Xdf.index.set_names(["date","asset"])
future=ret.shift(-1).stack().rename("next_return"); future.index=future.index.set_names(["date","asset"])
panel=Xdf.join(future,how="inner").replace([np.inf,-np.inf],np.nan).dropna()
# Remove exact zero outcomes from the binary task; count is recorded in the protocol.
panel=panel.loc[panel.next_return!=0].copy()
panel["label"]=np.where(panel.next_return>0,1,-1)
dates=panel.index.get_level_values("date")
train=dates<=TRAIN_END; valid=(dates>=VAL_START)&(dates<=VAL_END); final_train=dates<=VAL_END; test=dates>=TEST_START
X=panel[Xdf.columns].to_numpy(float); y=panel.label.to_numpy(int)

def scale(trainX,*others):
 mean=trainX.mean(0); sd=trainX.std(0); sd=np.where(sd<1e-10,1,sd)
 return [(a-mean)/sd for a in (trainX,*others)],mean,sd

def rff(x,gamma,rng):
 w=rng.normal(0,math.sqrt(2*gamma),size=(x.shape[1],RFF_COUNT)); phase=rng.uniform(0,2*math.pi,size=RFF_COUNT)
 z=math.sqrt(2/RFF_COUNT)*np.cos(x@w+phase)
 return z,(w,phase)
def map_rff(x,mapping):
 w,phase=mapping
 return math.sqrt(2/RFF_COUNT)*np.cos(x@w+phase)
def fit_svm(z,labels,C,seed):
 rng=np.random.default_rng(seed); n,d=z.shape; lam=1/(C*n); w=np.zeros(d); b=0.; updates=0
 # Full-batch Pegasos, matching the chapter's normalized-hinge convention.
 for _ in range(EPOCHS):
  updates+=1; eta=1/(lam*updates); active=labels*(z@w+b)<1
  w*=1-eta*lam
  if np.any(active):
   w+=eta*(z[active].T@labels[active])/n
   b+=eta*float(labels[active].sum())/n
  norm=np.linalg.norm(w); radius=1/math.sqrt(lam)
  if norm>radius: w*=radius/norm
 return w,float(b),int(np.sum(labels*(z@w+b)<=1+1e-8))
def balanced(ytrue,scores):
 pred=np.where(scores>=0,1,-1)
 pos=(ytrue==1); neg=~pos
 return float(.5*(np.mean(pred[pos]==1)+np.mean(pred[neg]==-1)))
def accuracy(ytrue,scores): return float(np.mean(np.where(scores>=0,1,-1)==ytrue))

def select(kind,xtr,ytr,xva,yva,p,seed):
 best=None; rows=[]
 gammas=(None,) if kind=="linear" else (1/p,4/p)
 for C in C_GRID:
  for gamma in gammas:
   if kind=="linear": ztr,zva,mapping=xtr,xva,None
   else:
    ztr,mapping=rff(xtr,gamma,np.random.default_rng(seed+int(gamma*p*1000)))
    zva=map_rff(xva,mapping)
   w,b,support=fit_svm(ztr,ytr,C,seed+int(C*100)+(0 if gamma is None else int(gamma*p*1000)))
   score=zva@w+b; ba=balanced(yva,score)
   rows.append({"C":C,"gamma":gamma,"validation_balanced_accuracy":ba,"support_fraction":support/len(ytr)})
   if best is None or ba>best[0]+1e-12: best=(ba,C,gamma)
 return best,rows

Xtr0=X[train]; ytr=y[train]; Xva0=X[valid]; yva=y[valid]; (scaled,mu,sd)=scale(Xtr0,Xva0)
xtr,xva=scaled
linear_choice,linear_grid=select("linear",xtr,ytr,xva,yva,X.shape[1],SEED)
rbf_choice,rbf_grid=select("rbf",xtr,ytr,xva,yva,X.shape[1],SEED+5000)

def refit_score(kind,choice):
 Xf=X[final_train]; yf=y[final_train]; Xt=X[test]; (scaled,mu,sd)=scale(Xf,Xt); zf,zt=scaled
 _,C,gamma=choice
 if kind=="linear": zfit,ztest,mapping=zf,zt,None
 else:
  zfit,mapping=rff(zf,gamma,np.random.default_rng(SEED+17000+int(gamma*X.shape[1]*1000)))
  ztest=map_rff(zt,mapping)
 w,b,support=fit_svm(zfit,yf,C,SEED+19000+int(C*100)+(0 if gamma is None else int(gamma*X.shape[1]*1000)))
 return ztest@w+b,support/len(yf),{"C":C,"gamma":gamma}

lin_score,lin_sv,lin_pars=refit_score("linear",linear_choice)
rbf_score,rbf_sv,rbf_pars=refit_score("rbf",rbf_choice)
yte=y[test]; yfinal=y[final_train]
majority_label=1 if yfinal.mean()>=0 else -1
majority_accuracy=float(np.mean(yte==majority_label))
results={
 "Majority-class baseline":{"balanced_accuracy":0.5,"accuracy":majority_accuracy,"predicted_class":majority_label},
 "Linear SVM":{"balanced_accuracy":balanced(yte,lin_score),"accuracy":accuracy(yte,lin_score),"support_fraction":lin_sv,"parameters":lin_pars},
 "RFF-RBF SVM":{"balanced_accuracy":balanced(yte,rbf_score),"accuracy":accuracy(yte,rbf_score),"support_fraction":rbf_sv,"parameters":rbf_pars},
}

def mean_monthly_balanced(scores,mask):
 sub=panel.loc[mask]; sc=pd.Series(scores,index=panel.index[mask]); vals=[]
 for _,g in sub.groupby(level="date"):
  yy=g.label.to_numpy(); ss=sc.loc[g.index].to_numpy()
  if len(np.unique(yy))==2: vals.append(balanced(yy,ss))
 return float(np.mean(vals)),len(vals)
lin_monthly,n_months=mean_monthly_balanced(lin_score,test); rbf_monthly,_=mean_monthly_balanced(rbf_score,test)

metrics={"experiment_id":"C52-MKT-SVM-01","status":"exploratory_chronological_market_data_classification_illustration","source":"Cached Yahoo Finance daily adjusted-close bars sampled monthly","snapshot_id":"market-pilot-20261212T152702Z","universe":list(FILES),"universe_rule":"Eleven current ETF symbols; includes equity, Treasury, corporate-credit, gold, real-estate and commodity exposures; not point-in-time or survivorship-free.","target":"sign of next-month adjusted-close log return; exact zero-return labels excluded","features":list(Xdf.columns),"sample":{"daily_start":str(prices.index[0].date()),"daily_end":str(prices.index[-1].date()),"training_feature_end":str(TRAIN_END.date()),"validation_start":str(VAL_START.date()),"validation_end":str(VAL_END.date()),"holdout_start":str(TEST_START.date()),"holdout_end":str(panel.index.get_level_values("date")[test].max().date()),"train_rows":int(train.sum()),"validation_rows":int(valid.sum()),"test_rows":int(test.sum()),"training_positive_label_fraction":float(np.mean(y[train]==1)),"validation_positive_label_fraction":float(np.mean(y[valid]==1)),"holdout_positive_label_fraction":float(np.mean(y[test]==1)),"exact_zero_labels_excluded":int((future==0).sum())},"protocol":{"scaling":"training-fold mean and standard deviation only","C_grid":list(C_GRID),"gamma_grid":"linear; RFF-RBF gamma in {1/p,4/p}","RFF_count":RFF_COUNT,"epochs":EPOCHS,"selection":"validation balanced accuracy; grid order breaks ties toward smaller C then smaller gamma","holdout_refit":"training plus validation; random feature map refit with fixed seed","calibration":"none; decision scores are not probabilities"},"validation":{"linear_candidates":linear_grid,"selected_linear":{"balanced_accuracy":linear_choice[0],"C":linear_choice[1]},"rbf_candidates":rbf_grid,"selected_rbf":{"balanced_accuracy":rbf_choice[0],"C":rbf_choice[1],"gamma":rbf_choice[2]}},"holdout":results,"mean_monthly_balanced_accuracy":{"linear":lin_monthly,"rff_rbf":rbf_monthly,"months_with_both_classes":n_months},"limitations":["Current ETF symbols, not a point-in-time or survivorship-free universe; ETF inception dates define common sample.","Monthly labels share dates and market shocks; observations are dependent and no independent-row confidence interval is claimed.","Random Fourier features approximate the RBF kernel; results also depend on fixed optimization schedule and random map seed.","No calibration, portfolio construction, turnover, trading costs, financing, taxes, capacity or utility measure.","One validation period and a small grid; holdout results are descriptive and not evidence of profitable direction prediction."]}
OUT.mkdir(parents=True,exist_ok=True)
(OUT/"market_metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
# Validation candidate plot: balanced accuracy across C/gamma.
fig,ax=plt.subplots(figsize=(6.3,3.7))
labels=[f"Linear C={r['C']:g}" for r in linear_grid]+[f"RBF C={r['C']:g}, γ={r['gamma']:.3g}" for r in rbf_grid]
vals=[r["validation_balanced_accuracy"] for r in linear_grid+rbf_grid]
ax.bar(range(len(vals)),vals,color=["#0072B2"]*len(linear_grid)+["#009E73"]*len(rbf_grid))
ax.axhline(.5,color="#D55E00",ls="--",lw=1,label="0.50 reference")
ax.set_xticks(range(len(vals)),labels,rotation=40,ha="right",fontsize=7)
ax.set_ylabel("2015–2018 validation balanced accuracy")
ax.set_title("Validation selection only");ax.grid(axis="y",alpha=.2);ax.legend(frameon=False,fontsize=8);fig.tight_layout()
fig.savefig(OUT/"market_validation.pdf",metadata={"CreationDate":None,"ModDate":None});plt.close(fig)
fig,ax=plt.subplots(figsize=(5.4,3.5)); names=["0.50 reference","Linear SVM","RFF-RBF SVM"]; vals=[.5,results["Linear SVM"]["balanced_accuracy"],results["RFF-RBF SVM"]["balanced_accuracy"]]
ax.bar(names,vals,color=["#777777","#0072B2","#009E73"]);ax.axhline(.5,color="#D55E00",ls="--",lw=1)
ax.set_ylabel("2019–2026 holdout balanced accuracy");ax.set_ylim(.4,.6);ax.set_title("Direction classification");ax.grid(axis="y",alpha=.2);fig.tight_layout()
fig.savefig(OUT/"market_holdout.pdf",metadata={"CreationDate":None,"ModDate":None});plt.close(fig)
rows=[r"\begin{tabular}{lrrrr}\toprule",r"Model & $C$ & $\gamma$ & Holdout balanced accuracy & Support fraction \\",r"\midrule"]
rows.append(r"Reference & --- & --- & 0.500 & --- \\")
for name,par,sv in (("Linear SVM",lin_pars,lin_sv),("RFF-RBF SVM",rbf_pars,rbf_sv)):
 ga="---" if par["gamma"] is None else f"{par['gamma']:.4g}"
 rows.append(f"{name} & {par['C']:g} & {ga} & {results[name]['balanced_accuracy']:.3f} & {sv:.3f} " + r"\\")
rows.append(r"\bottomrule\end{tabular}")
(OUT/"market_results_table.tex").write_text("\n".join(rows)+"\n")
manifest={"experiment_id":metrics["experiment_id"],"inputs":{},"outputs":{},"generated_at_utc":pd.Timestamp.now(tz="UTC").isoformat()}
for sym,num in FILES.items():
 p=SNAPSHOT/f"{num}_yahoo_finance_yfinance_{sym}.json";manifest["inputs"][str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
manifest["inputs"][str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
for n in ("market_metrics.json","market_validation.pdf","market_holdout.pdf","market_results_table.tex"):
 p=OUT/n;manifest["outputs"][n]=hashlib.sha256(p.read_bytes()).hexdigest()
(OUT/"market_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
print(json.dumps({"validation":{"linear":metrics["validation"]["selected_linear"],"rbf":metrics["validation"]["selected_rbf"]},"holdout":results,"monthly_balanced_accuracy":metrics["mean_monthly_balanced_accuracy"],"sample":metrics["sample"]},indent=2))
