"""Walk-forward HRP illustration on nine Yahoo sector ETF histories."""
from __future__ import annotations
import csv, json, os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
PANEL=ROOT/"datasets/private/market-returns-market-pilot-20261212T152214Z-yahoo-only"
OUT=ROOT/"datasets/private/chapter33-sector-hrp-v1"
MPL=ROOT/"datasets/private/matplotlib-cache"; MPL.mkdir(parents=True,exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR",str(MPL))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram
SECTORS=("XLB","XLE","XLF","XLI","XLK","XLP","XLU","XLV","XLY")
WINDOW=60; COST=0.001

def monthly(symbol):
    grouped={}
    with (PANEL/f"{symbol.lower()}_daily_returns.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            value=row.get("yahoo_adj_close_total_return_basis")
            if value: grouped[row["date"][:7]]=float(value)
    return grouped

def stats(r):
    r=np.asarray(r,float); wealth=np.cumprod(1+r); dd=wealth/np.maximum.accumulate(np.r_[1.,wealth])[1:]-1
    sd=float(r.std(ddof=1)); final=float(wealth[-1]); n=len(r)
    return {"months":n,"cagr":final**(12/n)-1,"volatility":sd*np.sqrt(12),"sharpe_zero_cash":float(r.mean()/sd*np.sqrt(12)),"max_drawdown":float(dd.min())}

def main():
    from evoquant.strategies.hrp import corr_distance,hrp_weights,leaf_order,linkage
    from evoquant.strategies.risk_parity import erc_weights,min_variance
    px={s:monthly(s) for s in SECTORS}; months=sorted(set.intersection(*(set(v) for v in px.values())))
    levels=np.column_stack([[px[s][m] for m in months] for s in SECTORS]); returns=levels[1:]/levels[:-1]-1; ret_months=months[1:]
    methods=("HRP average","HRP complete","HRP single","Equal weight","ERC","Minimum variance")
    perf={m:[] for m in methods}; weights={m:[] for m in methods}; turnovers={m:[] for m in methods}; held={m:None for m in methods}
    for t in range(WINDOW,len(ret_months)):
        train=returns[t-WINDOW:t]; cov=np.cov(train,rowvar=False,ddof=1)
        candidates={"HRP average":hrp_weights(cov,"average"),"HRP complete":hrp_weights(cov,"complete"),"HRP single":hrp_weights(cov,"single"),"Equal weight":np.full(len(SECTORS),1/len(SECTORS)),"ERC":erc_weights(cov),"Minimum variance":min_variance(cov)}
        for name,w in candidates.items():
            gross=float(w@returns[t]); trade=float(np.abs(w-(held[name] if held[name] is not None else np.zeros(len(SECTORS)))).sum())
            perf[name].append(gross-COST*trade); turnovers[name].append(trade); weights[name].append(w.copy())
            held[name]=w*(1+returns[t])/(1+gross)
    eval_months=ret_months[WINDOW:]; OUT.mkdir(parents=True,exist_ok=True); summaries=[]
    for name in methods:
        row=stats(perf[name]); wm=np.asarray(weights[name])
        row.update({"portfolio":name,"initial_deployment_turnover":float(turnovers[name][0]),"mean_monthly_turnover_after_deployment":float(np.mean(turnovers[name][1:])),"mean_effective_assets":float(np.mean(1/np.sum(wm*wm,axis=1))),"largest_average_weight":float(np.mean(np.max(wm,axis=1)))})
        summaries.append(row)
    with (OUT/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0])); w.writeheader(); w.writerows(summaries)
    with (OUT/"weights.csv").open("w",newline="") as f:
        w=csv.writer(f); w.writerow(["month","method",*SECTORS])
        for name in methods:
            for month,weight in zip(eval_months,weights[name]): w.writerow([month,name,*map(float,weight)])
    table="\\begin{tabular}{lrrrrr}\\toprule\nPortfolio & CAGR & Vol. & Sharpe & Max DD & Eff. assets \\\\\n\\midrule\n"
    for x in summaries: table+=f"{x['portfolio']} & {100*x['cagr']:.2f}\\% & {100*x['volatility']:.2f}\\% & {x['sharpe_zero_cash']:.2f} & {100*x['max_drawdown']:.2f}\\% & {x['mean_effective_assets']:.2f} \\\\\n"
    table+="\\bottomrule\\end{tabular}\n"; (ROOT/"research/experiments/ch33/market_summary.tex").write_text(table)
    # Walk-forward wealth and average-linkage HRP weights.
    fig,axes=plt.subplots(2,1,figsize=(10,7),gridspec_kw={"height_ratios":[1.2,1]})
    for name in methods:
        axes[0].plot(eval_months,np.cumprod(1+np.asarray(perf[name])),label=name,lw=1.0)
    axes[0].set_ylabel("Growth of $1, net of scenario costs"); axes[0].legend(frameon=False,ncol=3,fontsize=7); axes[0].grid(alpha=.22)
    axes[1].stackplot(eval_months,np.asarray(weights["HRP average"]).T,labels=SECTORS,alpha=.86)
    axes[1].set_ylabel("HRP average-linkage weight"); axes[1].set_xlabel("Month"); axes[1].set_ylim(0,1); axes[1].legend(frameon=False,ncol=5,fontsize=7,loc="upper center"); axes[1].grid(axis="y",alpha=.2)
    idx=list(range(0,len(eval_months),max(1,len(eval_months)//9)))
    for ax in axes: ax.set_xticks(idx,[eval_months[i][:4] for i in idx])
    fig.suptitle("Walk-forward sector allocation: nine SPDR sector ETFs"); fig.tight_layout(); fig.savefig(ROOT/"research/experiments/ch33/market_hrp.pdf",bbox_inches="tight"); plt.close(fig)
    # Latest available 60-month formation tree and quasi-diagonal correlation heatmap.
    recent=returns[-WINDOW:]; cov=np.cov(recent,rowvar=False,ddof=1); vol=np.sqrt(np.diag(cov)); corr=cov/np.outer(vol,vol); np.fill_diagonal(corr,1)
    merges=linkage(corr_distance(corr),"average"); order=leaf_order(merges,len(SECTORS)); Z=np.asarray(merges,float)
    fig,(ax1,ax2)=plt.subplots(2,1,figsize=(9,6.6),gridspec_kw={"height_ratios":[.9,1.2]})
    dendrogram(Z,labels=SECTORS,ax=ax1,leaf_rotation=0,color_threshold=0); ax1.set_ylabel("Correlation distance"); ax1.set_title(f"Average-linkage sector tree, formation through {months[-1]}")
    im=ax2.imshow(corr[np.ix_(order,order)],vmin=-1,vmax=1,cmap="coolwarm"); ax2.set_xticks(range(len(order)),[SECTORS[i] for i in order],rotation=35,ha="right"); ax2.set_yticks(range(len(order)),[SECTORS[i] for i in order]); ax2.set_title("Correlation matrix in quasi-diagonal order"); fig.colorbar(im,ax=ax2,fraction=.04,pad=.03); fig.tight_layout(); fig.savefig(ROOT/"research/experiments/ch33/market_hrp_tree.pdf",bbox_inches="tight"); plt.close(fig)
    manifest={"assets":SECTORS,"source":"Yahoo Finance adjusted-close total-return histories","monthly_levels":[months[0],months[-1]],"evaluation_window":[eval_months[0],eval_months[-1]],"evaluation_months":len(eval_months),"estimation_window_months":WINDOW,"linkage":"average for reported HRP; single and complete included as sensitivity cases","cost_bps_per_dollar_traded":COST*10000,"rebalance":"monthly walk-forward; weights from prior 60 returns, then held with market drift until next month-end rebalance","limitations":["Nine sector ETFs are a narrow realized universe, not a large-cap point-in-time stock universe.","Adjusted closes are retrospective total-return histories, not point-in-time executable prices.","No delisted securities, sector membership vintages, borrowing, taxes or market impact are modeled.","One historical period and fixed construction settings; no general superiority claim."]}
    (OUT/"manifest.json").write_text(json.dumps({**manifest,"results":summaries},indent=2)+"\n")
    print(json.dumps({**manifest,"results":summaries},indent=2))
if __name__=="__main__": main()
