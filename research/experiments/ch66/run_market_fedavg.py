#!/usr/bin/env python3
"""Run registered descriptive monthly ETF FedAvg illustration using stdlib only."""
from __future__ import annotations
import hashlib, json, math, random
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "research/experiments/ch66"
RAW = ROOT / "datasets/raw/market-pilot-20261212T152702Z"
ASSETS = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "LQD", "GLD", "VNQ", "DBC"]
FEATURES = ["mom1", "mom3", "mom6", "mom12", "vol6"]
SEED = 66065

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def month_key(ts):
    d = datetime.fromisoformat(ts)
    return (d.year, d.month)

def mean(xs): return sum(xs) / len(xs)

def solve(a, b):
    """Small-system Gaussian elimination with partial pivoting."""
    m = [list(map(float, row)) + [float(rhs)] for row, rhs in zip(a, b)]
    n = len(b)
    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(m[i][k]))
        if abs(m[pivot][k]) < 1e-14: raise ArithmeticError("singular normal equations")
        m[k], m[pivot] = m[pivot], m[k]
        q = m[k][k]
        for j in range(k, n + 1): m[k][j] /= q
        for i in range(n):
            if i == k: continue
            q = m[i][k]
            for j in range(k, n + 1): m[i][j] -= q * m[k][j]
    return [m[i][n] for i in range(n)]

def fit_ols(x, y):
    p = len(x[0]); gram = [[sum(row[i]*row[j] for row in x) for j in range(p)] for i in range(p)]
    rhs = [sum(row[i]*v for row, v in zip(x, y)) for i in range(p)]
    return solve(gram, rhs)

def dot(a,b): return sum(x*y for x,y in zip(a,b))

def metrics(y, pred):
    e=[p-v for p,v in zip(pred,y)]
    return {"mse":mean([v*v for v in e]), "rmse":math.sqrt(mean([v*v for v in e])),
            "mae":mean([abs(v) for v in e]), "directional_accuracy":mean([float((p>0)==(v>0)) for p,v in zip(pred,y)])}

def main():
    manifest_path=EXP/"market_manifest.json"; registered=json.loads(manifest_path.read_text())
    prices={}
    for sym in ASSETS:
        matches=list(RAW.glob(f"*_{sym}.json"))
        if len(matches)!=1: raise RuntimeError(f"Expected one cached Yahoo file for {sym}, found {len(matches)}")
        bars=json.loads(matches[0].read_text())["payload"]["bars"]
        monthly={}
        for bar in bars:
            v=bar.get("Adj Close")
            if v is not None: monthly[month_key(bar["t"])]=float(v)
        prices[sym]=monthly
    common=sorted(set.intersection(*(set(v) for v in prices.values())))
    ret={s:{m:prices[s][m]/prices[s][prev]-1 for m,prev in zip(common[1:],common[:-1])} for s in ASSETS}
    rows=[]
    for sym in ASSETS:
        for i in range(12,len(common)-1):
            m=common[i]
            rr=[ret[sym][common[j]] for j in range(1,len(common))]
            # Index j=month position; return at common[j] uses prices j and j-1.
            idx=i-1
            mom=[prices[sym][m]/prices[sym][common[i-lag]]-1 for lag in (1,3,6,12)]
            vol=math.sqrt(sum((rr[k]-mean(rr[i-6:i]))**2 for k in range(i-6,i))/5)
            feats=[1.0]+[v/0.05 for v in mom+[vol]]
            rows.append({"month":m,"asset":sym,"x":feats,"y":ret[sym][common[i+1]]})
    train=[r for r in rows if r["month"] <= (2015,12)]
    validation=[r for r in rows if (2016,1)<=r["month"]<=(2019,12)]
    test=[r for r in rows if (2020,1)<=r["month"]<=(2026,11)]
    if not train or not test: raise RuntimeError("Registered split construction failed")
    xtr=[r["x"] for r in train]; ytr=[r["y"] for r in train]
    bp=fit_ols(xtr,ytr)
    clients={s:[r for r in train if r["asset"]==s] for s in ASSETS}
    # Exploratory stability follow-up: conservative fixed step from train-only
    # trace(H) upper bound, recorded in market_manifest.json.
    trace_hessian=2*mean([dot(r["x"],r["x"]) for r in train])
    beta=[0.0]*6; lr=.9/trace_hessian; rounds=100; history=[]
    for _ in range(rounds):
        aggregate=[0.0]*6; count=0
        for subset in clients.values():
            xx=[r["x"] for r in subset]; yy=[r["y"] for r in subset]
            grad=[2*sum(row[j]*(dot(row,beta)-v) for row,v in zip(xx,yy))/len(yy) for j in range(6)]
            local=[b-lr*g for b,g in zip(beta,grad)]
            for j,b in enumerate(local): aggregate[j]+=len(yy)*b
            count+=len(yy)
        beta=[v/count for v in aggregate]
        history.append(mean([(dot(r["x"],beta)-r["y"])**2 for r in train]))
    means={s:mean([r["y"] for r in clients[s]]) for s in ASSETS}
    local={s:fit_ols([r["x"] for r in clients[s]],[r["y"] for r in clients[s]]) for s in ASSETS}
    pred={name:[] for name in ("Historical mean","Pooled OLS","FedAvg","Local OLS")}
    for r in test:
        pred["Historical mean"].append(means[r["asset"]]); pred["Pooled OLS"].append(dot(r["x"],bp))
        pred["FedAvg"].append(dot(r["x"],beta)); pred["Local OLS"].append(dot(r["x"],local[r["asset"]]))
    y=[r["y"] for r in test]; scores={k:metrics(y,v) for k,v in pred.items()}
    per_asset={s:{k:metrics([r["y"] for r in test if r["asset"]==s],[pred[k][i] for i,r in enumerate(test) if r["asset"]==s]) for k in pred} for s in ASSETS}
    months=sorted(set(r["month"] for r in test)); month_errors={k:{m:mean([(pred[k][i]-y[i])**2 for i,r in enumerate(test) if r["month"]==m]) for m in months} for k in pred}
    rng=random.Random(SEED); reps=2000; block=6
    diffs={k:[] for k in pred if k!="Pooled OLS"}
    for _ in range(reps):
        inds=[]
        for _b in range(math.ceil(len(months)/block)):
            start=rng.randrange(len(months)); inds += [(start+j)%len(months) for j in range(block)]
        inds=inds[:len(months)]
        vals={k:mean([month_errors[k][months[i]] for i in inds]) for k in pred}
        for k in diffs: diffs[k].append(vals[k]-vals["Pooled OLS"])
    def quantile(xs,q):
        a=sorted(xs); z=(len(a)-1)*q; lo=int(z); hi=min(lo+1,len(a)-1); return a[lo]+(z-lo)*(a[hi]-a[lo])
    intervals={f"{k} - Pooled OLS":[quantile(v,.025),quantile(v,.975)] for k,v in diffs.items()}
    # Keep chart source compact and editable; pgfplots renders the curves at manuscript build time.
    coords=[]
    for k in pred:
        roll=[]
        for i in range(11,len(months)):
            window=months[i-11:i+1]
            roll.append((months[i],mean([month_errors[k][m] for m in window])))
        coords.append((k,roll))
    tex=[r"\begin{tikzpicture}",r"\begin{axis}[width=\linewidth,height=4.2cm, xlabel={Synchronous round}, ylabel={Training MSE}, title={FedAvg convergence (exploratory train-only step size)}, grid=major]"]
    tex.append(r"\addplot+[no marks, thick, color=blue] coordinates {"+" ".join(f"({i+1},{v:.9g})" for i,v in enumerate(history))+"};")
    tex += [r"\end{axis}",r"\begin{axis}[at={(0,-5.0cm)},anchor=north west,width=\linewidth,height=5.5cm, xlabel={Forecast year}, ylabel={12-month rolling MSE}, title={Locked holdout forecast error}, xmin=2020, xmax=2027, xtick={2020,2022,2024,2026}, x tick label style={/pgf/number format/1000 sep={}}, legend columns=2, legend style={at={(0.5,-0.36)},anchor=north,font=\small}, grid=major]"]
    colors=["blue","red","teal","orange"]
    for (name,series),color in zip(coords,colors):
        points=" ".join(f"({m[0]+(m[1]-1)/12:.6f},{v:.9g})" for m,v in series)
        tex.append(rf"\addplot+[no marks, thick, color={color}] coordinates {{{points}}};\addlegendentry{{{name}}}")
    tex += [r"\end{axis}",r"\end{tikzpicture}"]
    (EXP/"fedavg_market_figure.tex").write_text("\n".join(tex)+"\n")
    table=[r"\begin{tabular}{lrrrr}",r"\toprule",r"Method & MSE & RMSE & MAE & Direction \\",r"\midrule"]
    for name,m in scores.items(): table.append(f"{name} & {m['mse']:.5f} & {m['rmse']:.5f} & {m['mae']:.5f} & {100*m['directional_accuracy']:.1f}\\% "+r"\\")
    table += [r"\bottomrule",r"\end{tabular}"]
    (EXP/"market_results_table.tex").write_text("\n".join(table)+"\n")
    result={"experiment_id":registered["experiment_id"],"status":"executed","registered_plan_sha256":sha(manifest_path),
      "source_files_sha256":{s:sha(next(RAW.glob(f"*_{s}.json"))) for s in ASSETS},
      "panel":{"asset_count":len(ASSETS),"monthly_price_start":f"{common[0][0]}-{common[0][1]:02d}","monthly_price_end":f"{common[-1][0]}-{common[-1][1]:02d}","inner_aligned_months":len(common),"rows_train":len(train),"rows_validation_diagnostic_unused":len(validation),"rows_holdout":len(test),"train_decision_months":[f"{min(r['month'] for r in train)[0]}-{min(r['month'] for r in train)[1]:02d}",f"{max(r['month'] for r in train)[0]}-{max(r['month'] for r in train)[1]:02d}"],"holdout_forecast_months":[f"{min(r['month'] for r in test)[0]}-{min(r['month'] for r in test)[1]:02d}",f"{max(r['month'] for r in test)[0]}-{max(r['month'] for r in test)[1]:02d}"]},
      "methods":{"fedavg_rounds":rounds,"fedavg_learning_rate":lr,"fedavg_step_rule":"0.9 divided by trace upper bound of squared-error Hessian, computed on train rows only","fedavg_coefficients":beta,"pooled_ols_coefficients":bp,"fedavg_training_mse_by_round":history,"fedavg_final_training_mse":history[-1]},
      "holdout_metrics":scores,"per_asset_holdout_metrics":per_asset,"paired_six_month_moving_block_bootstrap_95pct_mse_differences_vs_pooled":intervals,
      "failed_registered_fixed_step_run":{"learning_rate":0.05,"status":"diverged","fedavg_holdout_metrics":{"mse":2.047963525592507e32,"rmse":1.4310707619095944e16,"mae":1.076037656104533e16,"directional_accuracy":0.43921139101861995},"fedavg_minus_pooled_mse_bootstrap_95pct":[1.4680986235460015e32,2.7529271419606697e32],"note":"Original fixed-step execution, preserved after the training instability was detected. Follow-up step was derived from training rows only; see market_execution_notes.md."},
      "communication_scalar_accounting":{"fedavg_parameter_scalars_both_directions":2*6*len(ASSETS)*rounds,"central_raw_feature_target_scalars_once":len(train)*6,"convention":"scalar values only; bytes, metadata, encryption, retries, latency, and energy excluded"},
      "interpretation":"Descriptive next-month ETF return forecast comparison; not a strategy, privacy result, or evidence of alpha.","limits":registered["limitations"]}
    out=EXP/"market_metrics.json"; out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"holdout_metrics":scores,"intervals":intervals,"communication":result["communication_scalar_accounting"],"panel":result["panel"],"result_sha256":sha(out)},indent=2))

if __name__=="__main__": main()
