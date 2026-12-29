#!/usr/bin/env python3
"""Run registered C68-SEARCH-01 synthetic optimizer comparison."""
import csv
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
R = 200
BUDGET = 25
SEED = 68011
NOISE_SD = 0.05
LENGTH = 0.18


def feasible(x):
    return 0.0 <= x[0] <= 1.0 and 0.0 <= x[1] <= 1.0 and sum(x) <= 1.5 + 1e-12


def sample_feasible(rng):
    while True:
        x = (rng.random(), rng.random())
        if feasible(x):
            return x


def objective(x, center):
    a = math.exp(-0.5 * ((x[0]-center[0])/0.16)**2 - 0.5 * ((x[1]-center[1])/0.21)**2)
    c2 = (0.9-center[0], 0.9-center[1])
    b = 0.72 * math.exp(-0.5 * ((x[0]-c2[0])/0.23)**2 - 0.5 * ((x[1]-c2[1])/0.19)**2)
    ripple = 0.035 * math.sin(5*math.pi*x[0]) * math.cos(4*math.pi*x[1])
    return a + b + ripple


def grid_points():
    pts = []
    for i in range(5):
        x1 = i / 4
        max_x2 = min(1.0, 1.5-x1)
        for j in range(5):
            pts.append((x1, max_x2*j/4))
    return pts


def reflect_unit(v):
    v = v % 2.0
    return v if v <= 1.0 else 2.0-v


def evolutionary(rng, center):
    xs = [sample_feasible(rng) for _ in range(5)]
    ys = [objective(x, center)+rng.gauss(0, NOISE_SD) for x in xs]
    for gen in range(4):
        parent = xs[max(range(len(xs)), key=lambda i: ys[i])]
        sigma = 0.12
        children = []
        for _ in range(5):
            a = reflect_unit(parent[0]+rng.gauss(0, sigma))
            b = reflect_unit(parent[1]+rng.gauss(0, sigma))
            if a+b > 1.5:
                scale = 1.5/(a+b)
                a, b = a*scale, b*scale
            child = (a,b)
            children.append(child)
        xs.extend(children)
        ys.extend(objective(x, center)+rng.gauss(0, NOISE_SD) for x in children)
    return xs, ys


def kernel(a, b):
    return math.exp(-0.5*((a[0]-b[0])/LENGTH)**2 - 0.5*((a[1]-b[1])/LENGTH)**2)


def cholesky(a):
    n = len(a)
    L = [[0.0]*n for _ in range(n)]
    for i in range(n):
        for j in range(i+1):
            s = a[i][j] - sum(L[i][k]*L[j][k] for k in range(j))
            if i == j:
                L[i][j] = math.sqrt(max(s, 1e-14))
            else:
                L[i][j] = s/L[j][j]
    return L


def solve_lower(L, y):
    x=[]
    for i in range(len(y)):
        x.append((y[i]-sum(L[i][j]*x[j] for j in range(i)))/L[i][i])
    return x


def solve_upper_from_lower(L, y):
    n=len(y); x=[0.0]*n
    for i in range(n-1,-1,-1):
        x[i]=(y[i]-sum(L[j][i]*x[j] for j in range(i+1,n)))/L[i][i]
    return x


def norm_cdf(z):
    return 0.5*(1+math.erf(z/math.sqrt(2)))


def gp_ei(rng, center):
    xs=[sample_feasible(rng) for _ in range(5)]
    ys=[objective(x,center)+rng.gauss(0,NOISE_SD) for x in xs]
    pool=[(i/20,j/20) for i in range(21) for j in range(21) if i/20+j/20<=1.5]
    pool=[x for x in pool if all(math.dist(x,y)>1e-9 for y in xs)]
    for _ in range(BUDGET-len(xs)):
        n=len(xs)
        cov=[[kernel(xs[i],xs[j])+(0.0025+1e-8 if i==j else 0.0) for j in range(n)] for i in range(n)]
        L=cholesky(cov)
        z=solve_lower(L,ys)
        alpha=solve_upper_from_lower(L,z)
        best=max(ys)
        best_x=None; best_ei=-1.0
        for x in pool:
            k=[kernel(x,xi) for xi in xs]
            mu=sum(k[i]*alpha[i] for i in range(n))
            v=solve_lower(L,k)
            sd=math.sqrt(max(1.0-sum(q*q for q in v),1e-12))
            delta=mu-best-0.01
            q=delta/sd
            ei=delta*norm_cdf(q)+sd*math.exp(-0.5*q*q)/math.sqrt(2*math.pi)
            if ei>best_ei:
                best_ei,best_x=ei,x
        if best_x is None:
            best_x=sample_feasible(rng)
        xs.append(best_x)
        ys.append(objective(best_x,center)+rng.gauss(0,NOISE_SD))
        pool.remove(best_x)
    return xs,ys


def ci95(values, seed, draws=2000):
    rng=random.Random(seed); n=len(values); out=[]
    for _ in range(draws):
        out.append(sum(values[rng.randrange(n)] for _ in range(n))/n)
    out.sort()
    return [out[int(.025*draws)],out[int(.975*draws)]]


def main():
    master=random.Random(SEED)
    methods={"grid":[],"random":[],"evolutionary":[],"gp_ei":[]}
    for rep in range(R):
        rng=random.Random(master.randrange(2**32))
        c1=rng.uniform(.1,.8)
        c2=rng.uniform(.1,min(.9,1.5-c1))
        center=(c1,c2)
        proposals={}
        proposals["grid"]=(grid_points(),None)
        xr=[sample_feasible(rng) for _ in range(BUDGET)]
        proposals["random"]=(xr,[objective(x,center)+rng.gauss(0,NOISE_SD) for x in xr])
        proposals["evolutionary"]=evolutionary(rng,center)
        proposals["gp_ei"]=gp_ei(rng,center)
        for name,(xs,ys) in proposals.items():
            if ys is None:
                ys=[objective(x,center)+rng.gauss(0,NOISE_SD) for x in xs]
            idx=max(range(len(xs)),key=lambda i:ys[i])
            selected=xs[idx]
            latent=objective(selected,center)
            locked=latent+rng.gauss(0,NOISE_SD)
            methods[name].append({"replication":rep,"selected_x1":selected[0],"selected_x2":selected[1],
                                  "development_score":ys[idx],"latent_utility":latent,"locked_score":locked,
                                  "feasible":feasible(selected),"proposal_count":len(xs)})

    rows=[]
    for name,rs in methods.items():
        for r in rs: rows.append({"method":name,**r})
    with (ROOT/"replications.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

    summary={};
    for name,rs in methods.items():
        for metric in ("latent_utility","locked_score","development_score"):
            vals=[r[metric] for r in rs]
            summary.setdefault(name,{})[metric]={"mean":sum(vals)/R,"ci95":ci95(vals,SEED+len(summary)*7+len(metric))}
        summary[name]["mean_optimism"]=sum(r["development_score"]-r["latent_utility"] for r in rs)/R
        summary[name]["feasible_rate"]=sum(r["feasible"] for r in rs)/R
    pairs={}
    for a,b in [("gp_ei","grid"),("random","grid"),("evolutionary","random"),("gp_ei","random")]:
        ds=[methods[a][i]["latent_utility"]-methods[b][i]["latent_utility"] for i in range(R)]
        pairs[f"{a}_minus_{b}"]={"mean":sum(ds)/R,"ci95":ci95(ds,SEED+len(pairs)+100)}
    results={"experiment_id":"C68-SEARCH-01","replications":R,"budget_per_method":BUDGET,
             "methods":summary,"paired_latent_differences":pairs,
             "all_proposals_feasible":all(r["feasible"] and r["proposal_count"]==BUDGET for r in rows),
             "interpretation":"Synthetic search benchmark only; no market data or financial strategy returns."}
    (ROOT/"results.json").write_text(json.dumps(results,indent=2)+"\n")
    table=[]
    for name in ("grid","random","evolutionary","gp_ei"):
        s=summary[name]; lo,hi=s["locked_score"]["ci95"]
        label={"grid":"Grid","random":"Random","evolutionary":"Evolutionary","gp_ei":"GP-EI"}[name]
        table.append(f"{label} & {s['locked_score']['mean']:.3f} & [{lo:.3f}, {hi:.3f}] & {s['development_score']['mean']:.3f} & {s['feasible_rate']:.3f}" + " " + chr(92)*2)
    (ROOT/"results_table.tex").write_text("\n".join(table)+"\n")
    # Plot mean locked evaluation values and replication-level 95% CIs.
    names=["grid","random","evolutionary","gp_ei"]
    means=[summary[n]["locked_score"]["mean"] for n in names]
    cis=[summary[n]["locked_score"]["ci95"] for n in names]
    ymin=min(lo for lo,hi in cis)-.02; ymax=max(hi for lo,hi in cis)+.02
    y=lambda v: 10+48*(v-ymin)/(ymax-ymin)
    fig=[r"\setlength{\unitlength}{1mm}",r"\begin{picture}(125,70)",r"\put(24,10){\line(1,0){91}}",r"\put(24,10){\line(0,1){48}}"]
    for i,(m,(lo,hi),label) in enumerate(zip(means,cis,["Grid","Random","Evolution","GP-EI"])):
        x=34+i*22; ym=y(m)
        fig.extend([r"\put(%d,10){\rule{10mm}{%.3fmm}}"%(x-5,ym-10),
                    r"\put(%d,%.3f){\line(0,1){%.3f}}"%(x, y(lo),y(hi)-y(lo)),
                    r"\put(%d,%.3f){\line(1,0){6}}"%(x-3,y(lo)),
                    r"\put(%d,%.3f){\line(1,0){6}}"%(x-3,y(hi)),
                    r"\put(%d,3){\makebox(0,0){%s}}"%(x,label)])
    fig.extend([r"\put(3,43){\makebox(0,0)[l]{Locked score}}",r"\end{picture}"])
    (ROOT/"figure.tex").write_text("\n".join(fig)+"\n")
    print(json.dumps(results,indent=2))


if __name__=="__main__": main()
