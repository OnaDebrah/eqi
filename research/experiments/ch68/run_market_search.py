#!/usr/bin/env python3
"""Run registered ETF strategy-search illustration C68-MKT-SEARCH-01 (stdlib only)."""
from __future__ import annotations
import csv, hashlib, json, math
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
EXP=ROOT/"research/experiments/ch68"
RAW=ROOT/"datasets/raw/market-pilot-20261212T152702Z"
ASSETS=["SPY","QQQ","IWM","EFA","EEM","TLT","IEF","LQD","GLD","VNQ","DBC"]
LOOKBACKS=[3,6,9,12,18,24,36]
TOPKS=[1,2,3,4,5]
COST=0.001

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def month(ts):
    d=datetime.fromisoformat(ts); return (d.year,d.month)
def yearfrac(m): return m[0]+(m[1]-1)/12
def mean(v): return sum(v)/len(v)
def stdev(v):
    if len(v)<2: return 0.0
    m=mean(v); return math.sqrt(sum((x-m)**2 for x in v)/(len(v)-1))

def read_prices():
    data={}
    for symbol in ASSETS:
        files=list(RAW.glob(f"*_{symbol}.json"))
        if len(files)!=1: raise RuntimeError(f"Expected a unique cached file for {symbol}, got {len(files)}")
        bars=json.loads(files[0].read_text())["payload"]["bars"]
        monthly={}
        for b in bars:
            m=month(b["t"])
            if m>(2026,11): continue # December is incomplete at retrieval.
            p=b.get("Adj Close")
            if p is not None: monthly[m]=float(p)
        data[symbol]=monthly
    common=sorted(set.intersection(*(set(d) for d in data.values())))
    if not common: raise RuntimeError("No common monthly panel")
    ret={s:{m:data[s][m]/data[s][prev]-1 for m,prev in zip(common[1:],common[:-1])} for s in ASSETS}
    return data,common,ret

def target_weights(prices, months, i, lookback, topk):
    decision=months[i]; earlier=months[i-lookback]
    ranked=sorted(ASSETS,key=lambda s:(-(prices[s][decision]/prices[s][earlier]-1),s))
    eligible=[s for s in ranked if prices[s][decision]/prices[s][earlier]-1>0][:topk]
    if not eligible: return {s:0.0 for s in ASSETS}
    w={s:0.0 for s in ASSETS}
    for s in eligible: w[s]=1.0/len(eligible)
    return w

def simulate(prices, months, returns, decisions, mode, lookback=None, topk=None):
    prev={s:0.0 for s in ASSETS}; prev_cash=1.0; out=[]
    for i in decisions:
        decision=months[i]; targetmonth=months[i+1]
        if mode=="selected": target=target_weights(prices,months,i,lookback,topk)
        elif mode=="equal_weight": target={s:1/len(ASSETS) for s in ASSETS}
        elif mode=="spy_buy_hold":
            if len(out)==0 and prev_cash==1.0:
                target={s:(1.0 if s=="SPY" else 0.0) for s in ASSETS}
            else: target=prev.copy()
        else: raise ValueError(mode)
        # Half of L1 long-only weight changes is one-way traded notional.
        turnover=0.5*(sum(abs(target[s]-prev[s]) for s in ASSETS)+abs((1-sum(target.values()))-prev_cash))
        gross=sum(target[s]*returns[s][targetmonth] for s in ASSETS)
        cost=COST*turnover
        net=gross-cost
        out.append({"decision_month":decision,"target_month":targetmonth,"gross_return":gross,"turnover":turnover,"cost":cost,"net_return":net})
        denom=1+gross
        prev={s:(target[s]*(1+returns[s][targetmonth])/denom if denom>0 else target[s]) for s in ASSETS}
        prev_cash=((1-sum(target.values()))/denom if denom>0 else 0.0)
    return out

def summarize(rows):
    rs=[r["net_return"] for r in rows]
    wealth=1.0; peak=1.0; maxdd=0.0
    for r in rs:
        wealth*=1+r; peak=max(peak,wealth); maxdd=max(maxdd,1-wealth/peak)
    vol=stdev(rs)*math.sqrt(12); sharpe=(mean(rs)*math.sqrt(12)/stdev(rs) if stdev(rs)>0 else 0.0)
    ann=(wealth**(12/len(rs))-1) if wealth>0 else -1.0
    return {"months":len(rs),"cumulative_net_return":wealth-1,"annualized_geometric_return":ann,
      "annualized_volatility":vol,"sharpe_zero_rf":sharpe,"maximum_drawdown":maxdd,
      "annualized_one_way_turnover":mean([r["turnover"] for r in rows])*12,
      "annualized_cost_drag":mean([r["cost"] for r in rows])*12}

def main():
    manifest_path=EXP/"market_manifest.json"; manifest=json.loads(manifest_path.read_text())
    prices,months,returns=read_prices()
    first=next(i for i,m in enumerate(months) if m>=(2009,2))
    decisions=list(range(first,len(months)-1))
    candidates=[]
    for lb in LOOKBACKS:
        for k in TOPKS:
            sim=simulate(prices,months,returns,decisions,"selected",lb,k)
            valid=[r for r in sim if (2016,1)<=r["decision_month"]<=(2019,12)]
            score=summarize(valid)["sharpe_zero_rf"]
            candidates.append({"lookback_months":lb,"top_k":k,"validation_sharpe":score,"validation":summarize(valid)})
    # Stable tie break: candidates are in ascending lookback, then top-k order.
    selected=max(candidates,key=lambda x:x["validation_sharpe"])
    hold_decisions=[i for i in decisions if (2020,1)<=months[i]<=(2026,10)]
    # Evaluate the chosen strategy only on the holdout, starting from cash at
    # the boundary so the initial deployment turnover is included.
    strategies={
      "Validation-selected momentum":simulate(prices,months,returns,hold_decisions,"selected",selected["lookback_months"],selected["top_k"]),
      "Equal-weight 11 ETFs":simulate(prices,months,returns,hold_decisions,"equal_weight"),
      "SPY buy-and-hold":simulate(prices,months,returns,hold_decisions,"spy_buy_hold")}
    held=strategies
    metrics={name:summarize(rows) for name,rows in held.items()}
    # Output complete validation search trace; no candidate is ranked by holdout.
    with (EXP/"market_validation_candidates.csv").open("w",newline="") as f:
        fields=["lookback_months","top_k","validation_sharpe","annualized_geometric_return","annualized_volatility","maximum_drawdown","annualized_one_way_turnover"]
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for c in candidates:
            row={k:c[k] for k in ("lookback_months","top_k","validation_sharpe")}
            row.update({k:c["validation"][k] for k in fields[3:]}); w.writerow(row)
    curves=[]
    for name,rows in held.items():
        wealth=1.0
        for r in rows:
            wealth*=1+r["net_return"]
            curves.append((name,r["target_month"],wealth))
    display={"Validation-selected momentum":"Selected momentum","Equal-weight 11 ETFs":"Equal weight","SPY buy-and-hold":"SPY buy/hold"}
    colors={"Validation-selected momentum":"blue","Equal-weight 11 ETFs":"red","SPY buy-and-hold":"teal"}
    tex=[r"\begin{tikzpicture}",r"\begin{axis}[width=.94\linewidth,height=6.4cm,xlabel={Target year},ylabel={Growth of one unit},xmin=2020,xmax=2027,xtick={2020,2022,2024,2026}, x tick label style={/pgf/number format/1000 sep={}},title={Locked holdout wealth after turnover-cost scenario},legend columns=3,legend style={at={(0.5,-0.25)},anchor=north,font=\small},grid=major]"]
    for name in colors:
        pts=" ".join(f"({yearfrac(m):.6f},{v:.8f})" for nm,m,v in curves if nm==name)
        tex.append(rf"\addplot+[no marks,thick,color={colors[name]}] coordinates {{{pts}}};\addlegendentry{{{display[name]}}}")
    tex += [r"\end{axis}",r"\end{tikzpicture}"]
    (EXP/"market_figure.tex").write_text("\n".join(tex)+"\n")
    table=[r"\begin{tabular}{p{3.2cm}rrrrr}",r"\toprule",r"Portfolio & Return & Vol. & Sharpe & Max DD & Turnover \\",r"\midrule"]
    for name,m in metrics.items():
        table.append(f"{name} & {100*m['annualized_geometric_return']:.1f}\\% & {100*m['annualized_volatility']:.1f}\\% & {m['sharpe_zero_rf']:.2f} & {100*m['maximum_drawdown']:.1f}\\% & {100*m['annualized_one_way_turnover']:.0f}\\% "+r"\\")
    table += [r"\bottomrule",r"\end{tabular}"]
    (EXP/"market_results_table.tex").write_text("\n".join(table)+"\n")
    result={"experiment_id":manifest["experiment_id"],"status":"executed","registered_manifest_sha256":sha(manifest_path),
      "source_file_sha256":{s:sha(next(RAW.glob(f"*_{s}.json"))) for s in ASSETS},
      "panel":{"assets":ASSETS,"inner_aligned_monthly_prices":len(months),"price_start":f"{months[0][0]}-{months[0][1]:02d}","price_end_complete_month":f"{months[-1][0]}-{months[-1][1]:02d}","development_decision_months":len([i for i in decisions if (2009,2)<=months[i]<=(2015,12)]),"validation_decision_months":len([i for i in decisions if (2016,1)<=months[i]<=(2019,12)]),"holdout_decision_months":len(hold_decisions)},
      "candidate_count":len(candidates),"selected_by_validation":{"lookback_months":selected["lookback_months"],"top_k":selected["top_k"],"validation":selected["validation"]},
      "selection":{"objective":"Validation annualized Sharpe ratio, zero risk-free rate","cost_bps_per_unit_turnover":10,"candidate_search":"Exhaustive 35-candidate grid"},
      "locked_holdout_metrics":metrics,"selected_strategy_monthly_rows":held["Validation-selected momentum"],
      "limitations":manifest["limitations"],"interpretation":"Exploratory historical search case; not a deployable strategy or evidence of future alpha."}
    out=EXP/"market_results.json";out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"selected_candidate":{"lookback_months":selected["lookback_months"],"top_k":selected["top_k"],"validation_sharpe":selected["validation_sharpe"]},"holdout_metrics":metrics,"panel":result["panel"],"market_results_sha256":sha(out)},indent=2))

if __name__=="__main__": main()
