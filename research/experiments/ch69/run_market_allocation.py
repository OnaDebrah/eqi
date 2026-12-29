#!/usr/bin/env python3
"""Run registered historical ETF allocation illustration C69-MKT-ALLOC-01."""
from __future__ import annotations
import csv, hashlib, json, math, random
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
EXP=ROOT/"research/experiments/ch69"
RAW=ROOT/"datasets/raw/market-pilot-20261212T152702Z"
ASSETS=["SPY","QQQ","IWM","EFA","EEM","TLT","IEF","LQD","GLD","VNQ","DBC"]
WINDOW=36; COST=.001; CAP=.35; METHODS=["Equal weight","Inverse volatility","Equal risk contribution","EWMA return tilt","SPY buy-and-hold"]
SEED=69067

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def month(ts):
 d=datetime.fromisoformat(ts); return d.year,d.month
def yearfrac(m): return m[0]+(m[1]-1)/12
def mean(v): return sum(v)/len(v)
def stdev(v):
 if len(v)<2:return 0.0
 m=mean(v);return math.sqrt(sum((x-m)**2 for x in v)/(len(v)-1))

def read_panel():
 prices={}
 for s in ASSETS:
  fs=list(RAW.glob(f"*_{s}.json"))
  if len(fs)!=1: raise RuntimeError(f"Expected one cached Yahoo file for {s}, found {len(fs)}")
  bars=json.loads(fs[0].read_text())["payload"]["bars"]
  px={}
  for b in bars:
   m=month(b["t"])
   if m>(2026,11): continue
   if b.get("Adj Close") is not None: px[m]=float(b["Adj Close"])
  prices[s]=px
 months=sorted(set.intersection(*(set(x) for x in prices.values())))
 rets={s:{m:prices[s][m]/prices[s][prev]-1 for m,prev in zip(months[1:],months[:-1])} for s in ASSETS}
 return prices,months,rets

def project(v,cap=CAP):
 n=len(v);w=[max(0.0,float(x)) for x in v]
 if sum(w)<=0:w=[1/n]*n
 s=sum(w);w=[x/s for x in w]
 for _ in range(n+2):
  high=[i for i,x in enumerate(w) if x>cap+1e-14]
  if not high:break
  fixed=sum(cap for _ in high); free=[i for i in range(n) if i not in high]
  old=sum(w[i] for i in free)
  for i in high:w[i]=cap
  if free:
   for i in free:w[i]=(w[i]/old)*(1-fixed) if old else (1-fixed)/len(free)
 return [x/sum(w) for x in w]

def covariance(hist):
 n=len(ASSETS);m=len(hist);mu=[mean([row[j] for row in hist]) for j in range(n)]
 cov=[[sum((row[i]-mu[i])*(row[j]-mu[j]) for row in hist)/(m-1) for j in range(n)] for i in range(n)]
 # 15% shrinkage toward the sample covariance's diagonal.
 return [[cov[i][j]*(.85 if i!=j else 1.0) for j in range(n)] for i in range(n)]

def weights(method,hist):
 n=len(ASSETS)
 if method=="Equal weight":return [1/n]*n
 if method=="Inverse volatility":
  vols=[max(stdev([r[j] for r in hist]),1e-8) for j in range(n)]
  return project([1/x for x in vols])
 if method=="Equal risk contribution":
  cov=covariance(hist);w=[1/n]*n;target=1/n
  for _ in range(20):
   marginal=[sum(cov[i][j]*w[j] for j in range(n)) for i in range(n)]
   rc=[max(w[i]*marginal[i],1e-14) for i in range(n)]
   variance=max(sum(w[i]*marginal[i] for i in range(n)),1e-14)
   w=project([w[i]*math.sqrt(target*variance/rc[i]) for i in range(n)])
  return w
 # Decay-weighted expected return, softmax temperature, then capped simplex.
 decay=.94;ww=[decay**(len(hist)-1-i) for i in range(len(hist))];den=sum(ww)
 mu=[sum(hist[i][j]*ww[i] for i in range(len(hist)))/den for j in range(n)]
 z=[max(-20,min(20,x/.02)) for x in mu];mx=max(z);p=[math.exp(x-mx) for x in z]
 return project(p)

def simulate(prices,months,rets,decisions,method):
 prev=[0.0]*len(ASSETS);prev_cash=1.0;rows=[];weight_sum=[0.0]*len(ASSETS)
 for ix in decisions:
  m=months[ix];next_m=months[ix+1]
  if method=="SPY buy-and-hold":
   if not rows:w=[1.0 if s=="SPY" else 0.0 for s in ASSETS]
   else:w=prev[:]
  else:
   hist=[[rets[s][months[j]] for s in ASSETS] for j in range(ix-WINDOW+1,ix+1)]
   w=weights(method,hist)
  cash=max(0.0,1-sum(w));turn=.5*(sum(abs(w[i]-prev[i]) for i in range(len(w)))+abs(cash-prev_cash))
  gross=sum(w[i]*rets[s][next_m] for i,s in enumerate(ASSETS));cost=COST*turn;net=gross-cost
  rows.append({"decision_month":m,"target_month":next_m,"gross_return":gross,"turnover":turn,"cost":cost,"net_return":net})
  denom=1+gross
  prev=[w[i]*(1+rets[s][next_m])/denom for i,s in enumerate(ASSETS)] if denom>0 else w[:]
  prev_cash=cash/denom if denom>0 else 0
  for i,x in enumerate(w):weight_sum[i]+=x
 return rows,[x/len(decisions) for x in weight_sum]

def ce(rs,gamma=4):return 12*(mean(rs)-.5*gamma*stdev(rs)**2) # sample variance is substituted below for unbiased moments
def stats(rows):
 rs=[r["net_return"] for r in rows];m=mean(rs);v=stdev(rs)**2;vol=math.sqrt(v*12)
 wealth=1.0;peak=1.0;dd=0.0
 for r in rows:
  wealth*=1+r["net_return"];peak=max(peak,wealth);dd=max(dd,1-wealth/peak)
 return {"months":len(rs),"cumulative_net_return":wealth-1,"annualized_geometric_return":wealth**(12/len(rs))-1 if wealth>0 else -1,
   "annualized_volatility":vol,"sharpe_zero_rf":m/math.sqrt(v)*math.sqrt(12) if v>0 else 0,
   "maximum_drawdown":dd,"annualized_one_way_turnover":mean([r["turnover"] for r in rows])*12,
   "annualized_cost_drag":mean([r["cost"] for r in rows])*12,"annualized_CE_gamma4":12*(m-2*v)}

def main():
 manifest_path=EXP/"market_manifest.json";manifest=json.loads(manifest_path.read_text())
 prices,months,rets=read_panel();first=next(i for i,m in enumerate(months) if m>=(2009,2));
 dev=[i for i in range(first,len(months)-1) if (2009,2)<=months[i]<=(2013,12)]
 val=[i for i in range(first,len(months)-1) if (2014,1)<=months[i]<=(2019,12)]
 hold=[i for i in range(first,len(months)-1) if (2020,1)<=months[i]<=(2026,10)]
 all_rows={};avg_weights={};hmetrics={}
 for method in METHODS:
  rows,avgw=simulate(prices,months,rets,hold,method);all_rows[method]=rows;avg_weights[method]={s:avgw[i] for i,s in enumerate(ASSETS)};hmetrics[method]=stats(rows)
 rng=random.Random(SEED);B=2000;block=6;n=len(hold);boot={m:[] for m in METHODS if m!="Equal weight"}
 for _ in range(B):
  ids=[]
  for _b in range(math.ceil(n/block)):
   start=rng.randrange(n);ids.extend((start+j)%n for j in range(block))
  ids=ids[:n]
  base=12*(mean([all_rows["Equal weight"][i]["net_return"] for i in ids])-2*stdev([all_rows["Equal weight"][i]["net_return"] for i in ids])**2)
  for method in boot:
   sample=[all_rows[method][i]["net_return"] for i in ids]
   boot[method].append(12*(mean(sample)-2*stdev(sample)**2)-base)
 def quant(xs,q):
  xs=sorted(xs);p=(len(xs)-1)*q;l=int(p);h=min(l+1,len(xs)-1);return xs[l]+(p-l)*(xs[h]-xs[l])
 intervals={m:[quant(v,.025),quant(v,.975)] for m,v in boot.items()}
 # Record both transparent diagnostic and holdout summaries.
 diagnostic={}
 for method in METHODS:
  all_decisions=dev+val
  rows,_=simulate(prices,months,rets,all_decisions,method)
  diagnostic[method]={"development_months":len(dev),"validation_months":len(val),"validation_only_metrics":stats(rows[len(dev):])}
 # aligned monthly rows with all method returns for independent audit / chart
 with (EXP/"market_monthly_returns.csv").open("w",newline="") as f:
  fields=["decision_month","target_month"]+[m for m in METHODS]
  writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
  for j in range(len(hold)):
   row={"decision_month":"%04d-%02d"%months[hold[j]],"target_month":"%04d-%02d"%months[hold[j]+1]}
   row.update({m:all_rows[m][j]["net_return"] for m in METHODS});writer.writerow(row)
 # Figure: all holdout growth paths, x labels spaced at two-year increments.
 palette={METHODS[0]:"blue",METHODS[1]:"red",METHODS[2]:"teal",METHODS[3]:"orange",METHODS[4]:"black"}
 tex=[r"\begin{tikzpicture}",r"\begin{axis}[width=.94\linewidth,height=6.5cm,xlabel={Target year},ylabel={Growth of one unit},xmin=2020,xmax=2027,xtick={2020,2022,2024,2026}, x tick label style={/pgf/number format/1000 sep={}},title={Locked holdout wealth after turnover-cost scenario},legend columns=2,legend style={at={(0.5,-0.25)},anchor=north,font=\footnotesize},grid=major]"]
 for method in METHODS:
  w=1.0;pts=[]
  for row in all_rows[method]:
   w*=1+row["net_return"];pts.append(f"({row['target_month'][0]+(row['target_month'][1]-1)/12:.6f},{w:.8f})")
  tex.append(rf"\addplot+[no marks,thick,color={palette[method]}] coordinates {{{' '.join(pts)}}};\addlegendentry{{{method}}}")
 tex += [r"\end{axis}",r"\end{tikzpicture}"]
 (EXP/"market_figure.tex").write_text("\n".join(tex)+"\n")
 table=[r"\begin{tabular}{@{}lrrrrrr@{}}",r"\toprule",r"Method & CE & Ann. return & Ann. vol. & Sharpe & Max DD & Turnover \\",r"\midrule"]
 for m in METHODS:
  s=hmetrics[m];table.append(f"{m} & {100*s['annualized_CE_gamma4']:.1f}\\% & {100*s['annualized_geometric_return']:.1f}\\% & {100*s['annualized_volatility']:.1f}\\% & {s['sharpe_zero_rf']:.2f} & {100*s['maximum_drawdown']:.1f}\\% & {100*s['annualized_one_way_turnover']:.0f}\\% "+r"\\")
 table += [r"\bottomrule",r"\end{tabular}"]
 (EXP/"market_results_table.tex").write_text("\n".join(table)+"\n")
 result={"experiment_id":manifest["experiment_id"],"status":"executed","registered_manifest_sha256":sha(manifest_path),
   "source_hashes":{s:sha(next(RAW.glob(f"*_{s}.json"))) for s in ASSETS},
   "panel":{"asset_count":len(ASSETS),"months":len(months),"price_start":"%04d-%02d"%months[0],"price_end_complete":"%04d-%02d"%months[-1],"development_decisions":len(dev),"validation_diagnostic_decisions":len(val),"holdout_decisions":len(hold)},
   "methods":hmetrics,"paired_six_month_block_bootstrap_CE_differences_vs_equal_weight":intervals,
   "average_holdout_weights":avg_weights,"development_and_validation_diagnostics":diagnostic,
   "limits":manifest["limitations"],"interpretation":"Descriptive historical allocation comparison on ETF asset proxies; not evidence of investable strategy performance."}
 out=EXP/"market_results.json";out.write_text(json.dumps(result,indent=2)+"\n")
 print(json.dumps({"holdout_metrics":hmetrics,"paired_CE_intervals_vs_equal_weight":intervals,"panel":result["panel"],"results_sha256":sha(out)},indent=2))

if __name__=="__main__":main()
