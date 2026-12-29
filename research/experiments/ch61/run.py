"""Pure-standard-library C61-TEXT-01 synthetic timing and forecast experiment."""
import json, math, random, re
from pathlib import Path

OUT=Path(__file__).resolve().parent
NREP, NTRAIN, NTEST = 20, 4000, 2000
TCRIT=2.093024  # two-sided 95% t critical value, df=19
POS={"gain","gains","growth","improve","improves","improvement","profit","beat","beats","strong"}
NEG={"decline","declines","declined","fraud","impairment","loss","losses","risk","risks","below","weakened"}
NEGATORS={"no","not","never","without"}
TOK=re.compile(r"[a-z]+|\d+(?:\.\d+)?%?")
POS_TEXT=("profit growth improves outlook", "no loss reported and gains continue",
          "revenue beats forecast with strong demand", "margins improve and profit gains")
NEG_TEXT=("profit declined amid losses and risks", "not improved and losses continue",
          "revenue below forecast and margins weakened", "fraud risk grows and profit declines")
NEU_TEXT=("company announces quarterly results", "business reports routine operations",
          "quarterly update contains standard information")


def mean_ci(xs):
    n=len(xs); m=sum(xs)/n
    sd=math.sqrt(sum((x-m)**2 for x in xs)/(n-1))
    h=TCRIT*sd/math.sqrt(n)
    return {"mean":m,"ci95":[m-h,m+h]}


def score(text):
    toks=TOK.findall(text.lower()); total=0; flip=False
    for token in toks:
        if token in NEGATORS:
            flip=True; continue
        v=int(token in POS)-int(token in NEG)
        if v:
            total += -v if flip else v
            flip=False
    return total/max(1,len(toks))


def observations(seed, n):
    rng=random.Random(seed); out=[]; prev=0.0
    for _ in range(n):
        u=rng.random()
        z=-1 if u<.15 else (1 if u>.85 else 0)
        observed=z
        if z and rng.random()>.80: observed=-z
        text=rng.choice(NEG_TEXT if observed<0 else POS_TEXT) if observed else rng.choice(NEU_TEXT)
        available=rng.random()<.80
        r=.0015*z+.15*prev+rng.gauss(0,.01)
        out.append({"lag_return":prev,"target":r,"text":text,"available":available})
        prev=r
    return out


def features(row, mode):
    if mode=="price": return [1.0,row["lag_return"]]
    s=score(row["text"])
    if mode=="available":
        ok=row["available"]
        return [1.0,row["lag_return"],s if ok else 0.0,float(ok)]
    # Deliberately invalid: event date is substituted for system availability.
    return [1.0,row["lag_return"],s,1.0]


def solve(a,b):
    n=len(b); m=[a[i][:]+[b[i]] for i in range(n)]
    for col in range(n):
        pivot=max(range(col,n),key=lambda r:abs(m[r][col]))
        if abs(m[pivot][col])<1e-14: raise ArithmeticError("singular normal equations")
        m[col],m[pivot]=m[pivot],m[col]
        q=m[col][col]; m[col]=[v/q for v in m[col]]
        for r in range(n):
            if r==col: continue
            q=m[r][col]
            m[r]=[m[r][j]-q*m[col][j] for j in range(n+1)]
    return [m[i][-1] for i in range(n)]


def fit(rows,mode,ridge=1e-8):
    p=len(features(rows[0],mode)); xtx=[[0.0]*p for _ in range(p)]; xty=[0.0]*p
    for row in rows:
        x=features(row,mode); y=row["target"]
        for i in range(p):
            xty[i]+=x[i]*y
            for j in range(p): xtx[i][j]+=x[i]*x[j]
    for j in range(1,p): xtx[j][j]+=ridge
    return solve(xtx,xty)


def mse(rows,mode,beta):
    err=[]
    for row in rows:
        pred=sum(x*b for x,b in zip(features(row,mode),beta))
        err.append((row["target"]-pred)**2)
    return sum(err)/len(err)


rows=[]
for i in range(NREP):
    stream=observations(61000+i,NTRAIN+NTEST)
    train,test=stream[:NTRAIN],stream[NTRAIN:]
    models={mode:fit(train,mode) for mode in ("price","available","event_date_leak")}
    loss={mode:mse(test,mode,models[mode]) for mode in models}
    coverage=sum(row["available"] for row in test)/len(test)
    target_var=sum((row["target"]-sum(x["target"] for x in test)/len(test))**2 for row in test)/len(test)
    rows.append({"mse":loss,"delta_mse_available":loss["price"]-loss["available"],
                 "delta_mse_event_date_leak":loss["price"]-loss["event_date_leak"],
                 "r2":{mode:1-loss[mode]/target_var for mode in loss},"text_coverage":coverage})

metrics={
    "price_mse":mean_ci([r["mse"]["price"] for r in rows]),
    "available_text_mse":mean_ci([r["mse"]["available"] for r in rows]),
    "event_date_leak_mse":mean_ci([r["mse"]["event_date_leak"] for r in rows]),
    "delta_mse_available":mean_ci([r["delta_mse_available"] for r in rows]),
    "delta_mse_event_date_leak":mean_ci([r["delta_mse_event_date_leak"] for r in rows]),
    "r2_price":mean_ci([r["r2"]["price"] for r in rows]),
    "r2_available_text":mean_ci([r["r2"]["available"] for r in rows]),
    "r2_event_date_leak":mean_ci([r["r2"]["event_date_leak"] for r in rows]),
    "test_text_coverage":mean_ci([r["text_coverage"] for r in rows]),
}
obj={"experiment_id":"C61-TEXT-01","status":"executed","replications":NREP,
     "training_days":NTRAIN,"test_days":NTEST,"metrics":metrics,"replication_metrics":rows}
(OUT/"results.json").write_text(json.dumps(obj,indent=2)+"\n")
print(json.dumps(metrics,indent=2))
