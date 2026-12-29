"""Walk-forward robust allocation on four monthly Yahoo ETF total-return series."""
from __future__ import annotations
import csv, json, os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
PANEL=ROOT/"datasets/private/market-returns-market-pilot-20261212T152702Z-yahoo-only"
OUT=ROOT/"datasets/private/chapter32-market-robust-v1"
MPL=ROOT/"datasets/private/matplotlib-cache"; MPL.mkdir(parents=True,exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR",str(MPL))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ASSETS=("SPY","IEF","GLD","DBC")
WINDOW=60; COST=0.001; LAM=3.0; KAPPA=0.002; RHO=0.05; GAMMA=0.10; SHRINK=0.10

def load_monthly(symbol):
    with (PANEL/f"{symbol.lower()}_daily_returns.csv").open(newline="") as f:
        grouped={}
        for row in csv.DictReader(f):
            value=row.get("yahoo_adj_close_total_return_basis")
            if value: grouped[row["date"][:7]]=float(value)
    return grouped

def metrics(returns):
    r=np.asarray(returns,float); wealth=np.cumprod(1+r); dd=wealth/np.maximum.accumulate(np.r_[1.,wealth])[1:]-1
    sd=float(r.std(ddof=1)); final=float(wealth[-1]); years=len(r)/12
    return {"months":len(r),"cagr":final**(1/years)-1,"annual_volatility":sd*np.sqrt(12),
            "sharpe_zero_cash":float(r.mean()/sd*np.sqrt(12)),"max_drawdown":float(dd.min()),"terminal_wealth":final}

def main():
    from evoquant.strategies.robust import estimate, nominal_weights, robust_weights
    price={a:load_monthly(a) for a in ASSETS}; months=sorted(set.intersection(*(set(x) for x in price.values())))
    levels=np.column_stack([[price[a][m] for m in months] for a in ASSETS])
    matrix=levels[1:]/levels[:-1]-1; ret_months=months[1:]
    names=("Nominal","Ellipsoidal","Combined","Minimum variance","Equal weight")
    paths={n:[] for n in names}; held={n:None for n in names}; turnovers={n:[] for n in names}; weight_paths={n:[] for n in names}
    for t in range(WINDOW,len(ret_months)):
        mu_m,cov_m=estimate(matrix[t-WINDOW:t],shrink=SHRINK)
        mu,cov=12*mu_m,12*cov_m
        candidates={
            "Nominal":nominal_weights(mu,cov,LAM),
            "Ellipsoidal":robust_weights(mu,cov,KAPPA,0.,0.,LAM),
            "Combined":robust_weights(mu,cov,KAPPA,RHO,GAMMA,LAM),
            "Minimum variance":robust_weights(np.zeros(len(ASSETS)),cov,0.,0.,0.,1.),
            "Equal weight":np.full(len(ASSETS),1/len(ASSETS)),
        }
        for name,w in candidates.items():
            trade=float(np.abs(w-(held[name] if held[name] is not None else np.zeros(len(ASSETS)))).sum())
            gross=float(w@matrix[t]); paths[name].append(gross-COST*trade); turnovers[name].append(trade)
            weight_paths[name].append(w.copy())
            held[name]=w*(1+matrix[t])/(1+gross)
    eval_months=ret_months[WINDOW:]; summaries=[]
    OUT.mkdir(parents=True,exist_ok=True)
    for name in names:
        wmat=np.asarray(weight_paths[name]); result=metrics(paths[name])
        result.update({"portfolio":name,"initial_deployment_turnover":float(turnovers[name][0]),
                       "mean_monthly_turnover_after_deployment":float(np.mean(turnovers[name][1:])),
                       "mean_effective_number_of_assets":float(np.mean(1/np.sum(wmat*wmat,axis=1)))})
        summaries.append(result)
    with (OUT/"summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(summaries[0])); writer.writeheader(); writer.writerows(summaries)
    with (OUT/"weights.csv").open("w",newline="") as f:
        writer=csv.writer(f); writer.writerow(["month","method",*ASSETS])
        for method in names:
            for month,w in zip(eval_months,weight_paths[method]): writer.writerow([month,method,*map(float,w)])
    # Manuscript-ready table: compact, aggregate results only.
    tex="\\begin{tabular}{lrrrrr}\\toprule\nMethod & CAGR & Vol. & Sharpe & Max DD & Eff. assets \\\\\n\\midrule\n"
    for x in summaries:
        tex+=f"{x['portfolio']} & {100*x['cagr']:.2f}\\% & {100*x['annual_volatility']:.2f}\\% & {x['sharpe_zero_cash']:.2f} & {100*x['max_drawdown']:.2f}\\% & {x['mean_effective_number_of_assets']:.2f} \\\\\n"
    tex+="\\bottomrule\\end{tabular}\n"
    (ROOT/"research/experiments/ch32/market_summary.tex").write_text(tex)
    fig,axes=plt.subplots(2,1,figsize=(9.4,6.6),gridspec_kw={"height_ratios":[1.2,1]})
    for name in names:
        r=np.asarray(paths[name]); axes[0].plot(eval_months,np.cumprod(1+r),label=name,lw=1.1)
        wmat=np.asarray(weight_paths[name]); axes[1].plot(eval_months,1/np.sum(wmat*wmat,axis=1),label=name,lw=1.0)
    axes[0].set_ylabel("Growth of $1, net of illustrative costs"); axes[0].legend(frameon=False,ncol=3,fontsize=8); axes[0].grid(alpha=.22)
    axes[1].set_ylabel("Effective number of assets"); axes[1].set_xlabel("Month"); axes[1].legend(frameon=False,ncol=3,fontsize=8); axes[1].grid(alpha=.22)
    step=max(1,len(eval_months)//8); ids=list(range(0,len(eval_months),step))
    for ax in axes: ax.set_xticks(ids,[eval_months[i][:4] for i in ids],rotation=0)
    fig.suptitle("Walk-forward robust allocation: four ETF market proxies")
    fig.tight_layout(); fig.savefig(ROOT/"research/experiments/ch32/market_robust.pdf",bbox_inches="tight"); plt.close(fig)
    manifest={"assets":ASSETS,"level_window":[months[0],months[-1]],"evaluation_window":[eval_months[0],eval_months[-1]],"evaluation_months":len(eval_months),"estimation_window_months":WINDOW,"covariance_diagonal_shrinkage":SHRINK,"annual_risk_aversion":LAM,"mean_uncertainty_radius_annual":KAPPA,"covariance_uncertainty_rho":RHO,"ridge_gamma_annual":GAMMA,"cost_bps_per_dollar_traded":COST*10000,"rebalance":"monthly; trailing 60 returns only; apply to next month; weights drift between rebalances and trade costs are charged on actual target changes","results":summaries,"limitations":["Yahoo adjusted-close total-return histories are retrospective, not point-in-time executable prices.","The four ETFs are proxies, not direct or complete asset-class universes.","Robust radii and penalties are fixed from the chapter's method demonstration, not tuned on this historical evaluation.","One historical window; zero cash rate; no financing, taxes, leverage or market impact."]}
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(manifest,indent=2))
if __name__=="__main__": main()
