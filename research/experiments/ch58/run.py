"""Pure-Python preregistered synthetic graph feature-aggregation ablation."""
import json, math, random
from pathlib import Path
OUT=Path(__file__).resolve().parent
NREP,N,T,G=12,20,240,4
GRID=[.01,.1,1.,10.]
TC=2.200985  # two-sided 95% t critical value, df=11

def graph(rng):
    group=[i//(N//G) for i in range(N)]; a=[[0.]*N for _ in range(N)]
    for i in range(N):
        for step in (1,2):
            j=group[i]*(N//G)+((i%(N//G)+step)%(N//G)); a[i][j]=a[j][i]=1.
    for g in range(G):
        i=g*(N//G)+(N//G-1); j=((g+1)%G)*(N//G); a[i][j]=a[j][i]=1.
    w=[[a[i][j]/sum(a[i]) for j in range(N)] for i in range(N)]
    p=list(range(N)); rng.shuffle(p)
    return w,[[w[p[i]][p[j]] for j in range(N)] for i in range(N)]

def solve(a,b):
    n=len(b); m=[list(a[i])+[b[i]] for i in range(n)]
    for c in range(n):
        q=max(range(c,n),key=lambda r:abs(m[r][c])); m[c],m[q]=m[q],m[c]
        z=m[c][c]
        if abs(z)<1e-14: raise ArithmeticError("singular ridge system")
        m[c]=[v/z for v in m[c]]
        for r in range(n):
            if r!=c:
                z=m[r][c]; m[r]=[m[r][j]-z*m[c][j] for j in range(n+1)]
    return [m[i][-1] for i in range(n)]

def fit(x,y,lam):
    p=len(x[0]); n=len(y); xm=[sum(r[j] for r in x)/n for j in range(p)]; ym=sum(y)/n
    a=[[0.]*p for _ in range(p)]; b=[0.]*p
    for row,t in zip(x,y):
        z=[row[j]-xm[j] for j in range(p)]; t-=ym
        for i in range(p):
            b[i]+=z[i]*t
            for j in range(p): a[i][j]+=z[i]*z[j]
    for i in range(p): a[i][i]+=lam
    return xm,ym,solve(a,b)

def pred(m,x):
    xm,ym,b=m
    return [ym+sum((r[j]-xm[j])*b[j] for j in range(len(b))) for r in x]
def mse(y,p): return sum((a-b)**2 for a,b in zip(y,p))/len(y)
def ci(v):
    m=sum(v)/len(v); sd=math.sqrt(sum((x-m)**2 for x in v)/(len(v)-1)); h=TC*sd/math.sqrt(len(v))
    return {"mean":m,"ci95":[m-h,m+h]}

def rep(seed):
    rng=random.Random(seed); w,wr=graph(rng)
    common=[rng.gauss(0,1) for _ in range(T)]
    x=[[rng.gauss(0,1)*.85+common[t]*.15 for _ in range(N)] for t in range(T)]
    nw=[[(j,w[i][j]) for j in range(N) if w[i][j]] for i in range(N)]
    nr=[[(j,wr[i][j]) for j in range(N) if wr[i][j]] for i in range(N)]
    xw=[[sum(weight*x[t][j] for j,weight in row) for row in nw] for t in range(T)]
    xwr=[[sum(weight*x[t][j] for j,weight in row) for row in nr] for t in range(T)]
    y=[[0.]*N for _ in range(T)]
    for t in range(1,T):
        nb=[sum(w[i][j]*x[t][j] for j in range(N)) for i in range(N)]
        y[t]=[.15*y[t-1][i]+.35*x[t][i]+.45*nb[i]+rng.gauss(0,.8) for i in range(N)]
    def data(lo,hi,agg=None):
        xx=[]; yy=[]
        for t in range(lo,hi):
            for i in range(N):
                row=[y[t-1][i],x[t][i]]
                if agg is not None: row.append(agg[t][i])
                xx.append(row); yy.append(y[t][i])
        return xx,yy
    def choose(tr,va):
        xx,yy=tr; xv,yv=va
        return min(GRID,key=lambda z:mse(yv,pred(fit(xx,yy,z),xv)))
    tr=data(1,130); va=data(130,175); te=data(175,240)
    own=fit(*tr,choose(tr,va))
    gtr=data(1,130,xw); gva=data(130,175,xw); gte=data(175,240,xw); gm=fit(*gtr,choose(gtr,gva))
    rtr=data(1,130,xwr); rva=data(130,175,xwr); rte=data(175,240,xwr); rm=fit(*rtr,choose(rtr,rva))
    # Independent per-node fits with own lag and current own feature.
    node=[]
    for i in range(N):
        xt=[[y[t-1][i],x[t][i]] for t in range(1,130)]; yt=[y[t][i] for t in range(1,130)]
        xv=[[y[t-1][i],x[t][i]] for t in range(130,175)]; yv=[y[t][i] for t in range(130,175)]
        xe=[[y[t-1][i],x[t][i]] for t in range(175,240)]; ye=[y[t][i] for t in range(175,240)]
        lam=min(GRID,key=lambda z:mse(yv,pred(fit(xt,yt,z),xv)))
        node.extend([(a-b)**2 for a,b in zip(ye,pred(fit(xt,yt,lam),xe))])
    return {"zero":mse(te[1],[0.]*len(te[1])),"pooled_own":mse(te[1],pred(own,te[0])),"graph":mse(gte[1],pred(gm,gte[0])),"random_graph":mse(rte[1],pred(rm,rte[0])),"nodewise":sum(node)/len(node)}

rows=[rep(5800+i) for i in range(NREP)]
metrics={k:ci([r[k] for r in rows]) for k in rows[0]}
for a,b,k in [("graph","pooled_own","graph_minus_own"),("graph","nodewise","graph_minus_nodewise"),("graph","random_graph","graph_minus_random_graph")]: metrics[k]=ci([r[a]-r[b] for r in rows])
result={"experiment_id":"C58-GRAPH-01","status":"executed","replications":NREP,"nodes":N,"observations_per_node":T,"metrics":metrics,"replication_metrics":rows}
(OUT/"results.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(metrics,indent=2))
