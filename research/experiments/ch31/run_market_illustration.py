"""Rolling out-of-sample risk parity on monthly Yahoo ETF total returns."""
from __future__ import annotations
import csv, json, os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
PANEL=ROOT/"datasets/private/market-returns-market-pilot-20261212T152702Z-yahoo-only"
OUT=ROOT/"datasets/private/chapter31-market-risk-parity-v1"
MPL=ROOT/"datasets/private/matplotlib-cache"; MPL.mkdir(parents=True,exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR",str(MPL))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ASSETS=("SPY","IEF","GLD","DBC")
WINDOW=60
COST=0.001

def load_monthly(symbol):
    with (PANEL/f"{symbol.lower()}_daily_returns.csv").open(newline="") as f:
        grouped={}
        for r in csv.DictReader(f):
            v=r.get("yahoo_adj_close_total_return_basis")
            if v: grouped[r["date"][:7]]=(r["date"],float(v))
    return {m:row[1] for m,row in grouped.items()}

def erc(cov):
    from scipy.optimize import minimize
    n=len(cov); cov=np.asarray(cov,float); cov=(cov+cov.T)/2+np.eye(n)*1e-10
    b=np.full(n,1/n)
    def fun(w): return .5*w@cov@w-np.dot(b,np.log(np.maximum(w,1e-12)))
    def jac(w): return cov@w-b/np.maximum(w,1e-12)
    res=minimize(fun,np.ones(n),jac=jac,bounds=[(1e-8,None)]*n,
                 method="SLSQP",options={"ftol":1e-12,"maxiter":500})
    if not res.success: raise RuntimeError(f"ERC optimizer failed: {res.message}")
    w=np.maximum(res.x,0); return w/w.sum()

def metrics(r):
    r=np.asarray(r); wealth=np.cumprod(1+r); dd=wealth/np.maximum.accumulate(np.r_[1.,wealth])[1:]-1
    sd=float(r.std(ddof=1)); years=len(r)/12; final=float(wealth[-1])
    return {"months":len(r),"cagr":final**(1/years)-1,"annual_volatility":sd*np.sqrt(12),
            "sharpe_zero_cash":float(r.mean()/sd*np.sqrt(12)) if sd else None,
            "max_drawdown":float(dd.min()),"terminal_wealth":final}

def main():
    px={a:load_monthly(a) for a in ASSETS}
    months=sorted(set.intersection(*(set(x) for x in px.values())))
    rets={a:np.array([px[a][m]/px[a][months[i-1]]-1 for i,m in enumerate(months) if i>0]) for a in ASSETS}
    ret_months=months[1:]; matrix=np.column_stack([rets[a] for a in ASSETS])
    names=("Rolling ERC","Equal weight","60/40 equity/bond")
    P={n:[] for n in names}; turnover={n:[] for n in names}; weight_rows=[]
    held={n:None for n in names}
    for t in range(WINDOW,len(ret_months)):
        train=matrix[t-WINDOW:t]
        cov=np.cov(train,rowvar=False,ddof=1)
        candidates={"Rolling ERC":erc(cov),"Equal weight":np.full(len(ASSETS),1/len(ASSETS)),
                    "60/40 equity/bond":np.array([.6,.4,0.,0.])}
        for name,w in candidates.items():
            trade=float(np.abs(w-(held[name] if held[name] is not None else np.zeros(len(ASSETS)))).sum())
            fee=COST*trade
            P[name].append(float(w@matrix[t]-fee)); turnover[name].append(trade)
            if name=="Rolling ERC":
                weight_rows.append([ret_months[t],*map(float,w),trade])
            gross_return=float(w@matrix[t])
            held[name]=w*(1+matrix[t])/(1+gross_return)
    eval_months=ret_months[WINDOW:]
    OUT.mkdir(parents=True,exist_ok=True)
    paths=[]; summaries=[]
    for name in names:
        r=P[name]; wealth=np.cumprod(1+np.asarray(r)); met=metrics(r)
        met.update({"portfolio":name,"cost_bps_per_dollar_traded":COST*10000,
                    "initial_deployment_turnover":float(turnover[name][0]),
                    "mean_monthly_rebalance_turnover":float(np.mean(turnover[name][1:]))})
        summaries.append(met)
        paths.append((name,r,wealth))
    with (OUT/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0])); w.writeheader(); w.writerows(summaries)
    with (OUT/"rolling_erc_weights.csv").open("w",newline="") as f:
        w=csv.writer(f); w.writerow(["month",*ASSETS,"gross_turnover"]); w.writerows(weight_rows)
    figure=ROOT/"research/experiments/ch31/market_risk_parity.pdf"
    fig,axes=plt.subplots(2,1,figsize=(9.4,6.6),gridspec_kw={"height_ratios":[1.2,1]})
    for name,r,wealth in paths: axes[0].plot(eval_months,wealth,label=name,lw=1.2)
    axes[0].set_ylabel("Growth of $1, net of illustrative costs"); axes[0].legend(frameon=False,ncol=2); axes[0].grid(alpha=.23)
    wmat=np.array([row[1:5] for row in weight_rows])
    axes[1].stackplot(eval_months,wmat.T,labels=ASSETS,alpha=.88)
    axes[1].set_ylabel("Rolling ERC capital weight"); axes[1].set_xlabel("Month"); axes[1].set_ylim(0,1); axes[1].legend(frameon=False,ncol=4,loc="upper center"); axes[1].grid(axis="y",alpha=.2)
    for ax in axes:
        step=max(1,len(eval_months)//8); idx=list(range(0,len(eval_months),step)); ax.set_xticks(idx,[eval_months[i][:4] for i in idx],rotation=0)
    fig.suptitle("Rolling risk parity across equity, Treasury, gold and commodity ETFs")
    fig.tight_layout(); fig.savefig(figure,bbox_inches="tight"); plt.close(fig)
    summary={"assets":ASSETS,"price_source":"Yahoo Finance adjusted-close total-return histories","monthly_levels": [months[0],months[-1]],"evaluation_months":[eval_months[0],eval_months[-1]],"window_months":WINDOW,"rebalance":"monthly; weights estimated from preceding 60 monthly returns and applied to next month","transaction_cost_bps_per_dollar_traded":COST*10000,"limitations":["Adjusted closes are retrospective total-return histories, not point-in-time executable prices.","ETF proxies are not direct holdings in futures, cash bonds, spot commodities, or a broad investable universe.","No financing, taxes, leverage, shorting, or stress-dependent collateral costs.","The evaluation is one historical window; no claim of general superiority is made."],"results":summaries}
    (OUT/"manifest.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
if __name__=="__main__": main()
