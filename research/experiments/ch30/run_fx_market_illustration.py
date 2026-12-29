"""Build a lagged EUR/USD carry-component illustration from FRED/ALFRED."""
from __future__ import annotations
import csv, json, os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
RAW=ROOT/"datasets/raw/chapter30-fx-rates-20261212T180425Z"
OUT=ROOT/"datasets/private/chapter30-fx-market-v1"
MPL=ROOT/"datasets/private/matplotlib-cache"; MPL.mkdir(parents=True,exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR",str(MPL))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

def latest(sid):
    payload=json.loads((RAW/f"{sid}.json").read_text())["payload"]["observations"]
    by_date={}
    for row in payload:
        value=row.get("value")
        if value in (None,"."): continue
        key=row["date"]
        if key not in by_date or row.get("realtime_start","")>by_date[key][0]:
            by_date[key]=(row.get("realtime_start",""),float(value))
    return {d:v for d,(_,v) in by_date.items()}

def main():
    fx=latest("DEXUSEU"); eur=latest("IR3TIB01EZM156N"); usd=latest("IR3TIB01USM156N")
    month_end={}
    for day,val in sorted(fx.items()): month_end[day[:7]]=val
    months=sorted(set(month_end)&{d[:7] for d in eur}&{d[:7] for d in usd})
    rates_e={d[:7]:v for d,v in eur.items()}; rates_u={d[:7]:v for d,v in usd.items()}
    rows=[]
    for i in range(2,len(months)):
        prev,month,rate_month=months[i-1],months[i],months[i-2]
        if prev not in month_end or month not in month_end or rate_month not in rates_e or rate_month not in rates_u: continue
        fxret=month_end[month]/month_end[prev]-1
        er,ur=rates_e[rate_month],rates_u[rate_month]
        # Annualized percent monthly averages, lagged two full months; simple one-month accrual.
        carry=(er-ur)/100/12
        gross=(month_end[month]/month_end[prev])*(1+er/100/12)-(1+ur/100/12)
        rows.append((month,rate_month,month_end[month],er,ur,carry,fxret,gross))
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"eurusd_lagged_carry.csv").open("w",newline="") as f:
        w=csv.writer(f); w.writerow(["return_month","rate_observation_month","eurusd_usd_per_eur_month_end","eur_3m_interbank_pct","usd_3m_interbank_pct","lagged_rate_differential_monthly","eurusd_spot_return","funded_notional_proxy_return"]); w.writerows(rows)
    vals=np.array([[r[5],r[6],r[7]] for r in rows])
    summary={"n_months":len(rows),"first_return_month":rows[0][0],"last_return_month":rows[-1][0],"mean_lagged_rate_carry_monthly":float(vals[:,0].mean()),"mean_spot_return_monthly":float(vals[:,1].mean()),"mean_funded_proxy_monthly":float(vals[:,2].mean()),"funded_proxy_monthly_volatility":float(vals[:,2].std(ddof=1)),"negative_funded_proxy_month_fraction":float((vals[:,2]<0).mean()),"limitations":["FRED DEXUSEU is a reference exchange-rate series, not an executable quote.","Three-month interbank rates are monthly averages, not investor-specific funding or deposit rates.","Rates are lagged two full calendar months; newest available vintages are used, so this is not a point-in-time vintage backtest.","No bid-ask spread, collateral, basis, taxes, default, or financing constraints are modeled."]}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    dates=[r[0] for r in rows]
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12,
                         "xtick.labelsize": 10, "ytick.labelsize": 10,
                         "legend.fontsize": 10})
    fig,axes=plt.subplots(2,1,figsize=(9.5,6.2),sharex=True)
    axes[0].plot(dates,[r[3] for r in rows],label="Euro-area 3-month interbank",lw=1.1)
    axes[0].plot(dates,[r[4] for r in rows],label="US 3-month interbank",lw=1.1)
    axes[0].set_ylabel("Annualized rate (%)"); axes[0].legend(frameon=False,ncol=2); axes[0].grid(alpha=.22)
    axes[1].plot(dates,100*vals[:,0],label="Lagged rate differential / 12",lw=1.0)
    axes[1].plot(dates,100*vals[:,1],label="EUR/USD spot return",lw=.8,alpha=.8)
    axes[1].plot(dates,100*vals[:,2],label="Funded-notional proxy",lw=1.0,color="#222")
    axes[1].axhline(0,color="#555",lw=.6); axes[1].set_ylabel("Monthly return (%)"); axes[1].set_xlabel("Return month"); axes[1].legend(frameon=False,ncol=3,fontsize=8); axes[1].grid(alpha=.22)
    step=max(1,len(dates)//9); idx=list(range(0,len(dates),step)); axes[1].set_xticks(idx,[dates[i][:4] for i in idx],rotation=0)
    fig.suptitle("EUR/USD carry components with a conservative rate lag")
    fig.tight_layout(); fig.savefig(ROOT/"research/experiments/ch30/fx_carry_market.pdf",bbox_inches="tight"); plt.close(fig)
    print(json.dumps(summary,indent=2))
if __name__=="__main__": main()
