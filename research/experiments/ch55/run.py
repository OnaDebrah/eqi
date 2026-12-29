"""Preregistered synthetic MLP comparison for Chapter 55."""
from __future__ import annotations
import json, os, sys
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", "/tmp/qie-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"evoquant/python"))
from evoquant.ml.trees import GradientBoosting
REPS,DATES,ASSETS,P=30,72,24,8
TR,VA=36,18
GRID=(.01,.1,1.,10.)

def data(rng):
    state=np.zeros(DATES,dtype=int)
    state[0]=rng.integers(0,2)
    for t in range(1,DATES): state[t]=state[t-1] if rng.random()<.90 else 1-state[t-1]
    x=rng.normal(size=(DATES,ASSETS,P))
    y=.18*x[:,:,0]+.45*x[:,:,1]*x[:,:,2]+.32*state[:,None]*np.maximum(x[:,:,3],0)+.12*x[:,:,4]+rng.normal(0,.8,(DATES,ASSETS))
    return x.reshape(-1,P),y.reshape(-1),state

def ridge(x,y,lam):
    a=np.column_stack([np.ones(len(x)),x]); pen=np.eye(a.shape[1])*lam; pen[0,0]=0
    b=np.linalg.solve(a.T@a+pen,a.T@y)
    return b,lambda z:np.column_stack([np.ones(len(z)),z])@b

def init(rng,p,hidden):
    return [rng.normal(0,np.sqrt(2/p),(p,hidden)),np.zeros(hidden),rng.normal(0,np.sqrt(2/hidden),(hidden,1)),np.zeros(1)]

def pred(x,q):
    w,b,v,c=q; return (np.maximum(x@w+b,0)@v+c).ravel()

def mlp(x,y,xv,yv,seed):
    rng=np.random.default_rng(seed); q=init(rng,x.shape[1],16)
    m=[np.zeros_like(z) for z in q]; vv=[np.zeros_like(z) for z in q]
    best=None; bestloss=np.inf; patience=0; losses=[]
    for epoch in range(1,81):
        order=rng.permutation(len(x))
        for st in range(0,len(x),64):
            ix=order[st:st+64]; xb=x[ix]; yb=y[ix,None]
            w,b,v,c=q; z=xb@w+b; h=np.maximum(z,0); mask=(rng.random(h.shape)>=.10)/.90; hd=h*mask
            e=(hd@v+c-yb); do=2*e/len(ix)
            grads=[xb.T@((do@v.T)*mask*(z>0))+2e-4*w,(((do@v.T)*mask*(z>0)).sum(0)),hd.T@do+2e-4*v,do.sum(0)]
            for j,g in enumerate(grads):
                m[j]=.9*m[j]+.1*g; vv[j]=.999*vv[j]+.001*g*g
                q[j]-=.001*(m[j]/(1-.9**epoch))/(np.sqrt(vv[j]/(1-.999**epoch))+1e-8)
        loss=float(np.mean((pred(xv,q)-yv)**2)); losses.append(loss)
        if loss<bestloss-1e-8: bestloss=loss; best=[z.copy() for z in q]; patience=0
        else: patience+=1
        if patience>=8: break
    return best,losses

def ic_by_date(a,b):
    vals=[]
    for t in range(len(a)//ASSETS):
        aa=a[t*ASSETS:(t+1)*ASSETS]; bb=b[t*ASSETS:(t+1)*ASSETS]
        if np.std(aa)>0 and np.std(bb)>0: vals.append(np.corrcoef(np.argsort(np.argsort(aa)),np.argsort(np.argsort(bb)))[0,1])
    return float(np.mean(vals))

def main():
    runs=[]; representative=None
    for rep in range(REPS):
        rng=np.random.default_rng(550055+rep); xr,yr,state=data(rng)
        ix=np.arange(DATES*ASSETS).reshape(DATES,ASSETS)
        ti,vi,ei=ix[:TR].ravel(),ix[TR:TR+VA].ravel(),ix[TR+VA:].ravel()
        xm=xr[ti].mean(0); xs=xr[ti].std(0); xs[xs<1e-8]=1
        ym=yr[ti].mean(); ys=yr[ti].std(); ys=max(ys,1e-8)
        x=(xr-xm)/xs; y=(yr-ym)/ys
        rmods=[]
        for lam in GRID:
            _,f=ridge(x[ti],y[ti],lam); rmods.append((np.mean((f(x[vi])-y[vi])**2),lam,f))
        _,rlam,rf=min(rmods,key=lambda z:z[0])
        q,curve=mlp(x[ti],y[ti],x[vi],y[vi],550055+1000+rep)
        gb=GradientBoosting(n_trees=80,learning_rate=.05,max_depth=2,min_samples_leaf=25,subsample=1,bins=32,seed=550055+rep)
        gb.fit(x[ti],y[ti]); gcands=[(np.mean((gb.predict(x[vi],n_trees=k)-y[vi])**2),k) for k in (20,40,80)]
        _,gcount=min(gcands,key=lambda z:z[0])
        pr=pred(x[ei],q); rr=rf(x[ei]); gr=gb.predict(x[ei],n_trees=gcount)
        runs.append({"replication":rep,"mlp_mse":float(np.mean((pr-y[ei])**2)),"ridge_mse":float(np.mean((rr-y[ei])**2)),"boost_mse":float(np.mean((gr-y[ei])**2)),"mlp_ridge_diff":float(np.mean((pr-y[ei])**2)-np.mean((rr-y[ei])**2)),"mlp_boost_diff":float(np.mean((pr-y[ei])**2)-np.mean((gr-y[ei])**2)),"mlp_rank_ic":ic_by_date(yr[ei],pr*ys+ym),"ridge_lambda":rlam,"boost_trees":gcount,"mlp_epochs":len(curve)})
        if rep==0: representative=(curve, state, xr.reshape(DATES,ASSETS,P),yr.reshape(DATES,ASSETS))
    def summary(key):
        a=np.array([r[key] for r in runs]); se=a.std(ddof=1)/np.sqrt(len(a)); return {"mean":float(a.mean()),"sd":float(a.std(ddof=1)),"ci95":[float(a.mean()-2.04523*se),float(a.mean()+2.04523*se)]}
    metrics={k:summary(k) for k in ("mlp_mse","ridge_mse","boost_mse","mlp_ridge_diff","mlp_boost_diff","mlp_rank_ic")}
    (OUT/"results.json").write_text(json.dumps({"experiment_id":"C55-ANN-01","status":"executed","replications":REPS,"metrics":metrics,"runs":runs},indent=2)+"\n")
    # Conceptual network figure and paired forecast comparison.
    fig,ax=plt.subplots(figsize=(8,4.7)); layers=[(0,range(5)),(1,range(6)),(2,[2.5])]
    for x0,ids in layers:
        for j in ids: ax.scatter(x0,j,s=250,color="#51417a",zorder=3)
    for j in range(5):
        for k in range(6): ax.plot([0,1],[j,k],color="#b9b3ca",lw=.55,zorder=1)
    for j in range(6): ax.plot([1,2],[j,2.5],color="#b9b3ca",lw=.7,zorder=1)
    ax.text(0,-.8,"8 inputs",ha="center"); ax.text(1,-.8,"16 ReLU units",ha="center"); ax.text(2,1.7,"return score",ha="center")
    ax.text(1,5.7,"Dense affine maps followed by nonlinear activations",ha="center",fontsize=11)
    ax.set_xlim(-.35,2.4); ax.set_ylim(-1.3,6.1); ax.axis("off"); fig.tight_layout(); fig.savefig(OUT/"architecture.pdf"); plt.close(fig)
    names=["Ridge","MLP","Boosting"]; means=[metrics[k]["mean"] for k in ("ridge_mse","mlp_mse","boost_mse")]
    ses=[metrics[k]["sd"] for k in ("ridge_mse","mlp_mse","boost_mse")]
    fig,ax=plt.subplots(figsize=(7,4.4)); ax.bar(names,means,yerr=ses,capsize=4,color=["#91a7c7","#69558d","#85a99b"])
    ax.set_ylabel("Chronological test MSE (standardized target)"); ax.set_title("C55-ANN-01: 30 synthetic replications"); ax.text(.01,-.27,"Bars show means; whiskers show between-replication SD.\nLower is better.",transform=ax.transAxes,fontsize=8)
    fig.tight_layout(); fig.savefig(OUT/"test_mse.pdf"); plt.close(fig)
    curve=representative[0]; fig,ax=plt.subplots(figsize=(7,4)); ax.plot(np.arange(1,len(curve)+1),curve,color="#69558d"); ax.set(xlabel="Epoch",ylabel="Validation MSE",title="Representative replication: early stopping trace"); fig.tight_layout(); fig.savefig(OUT/"validation_curve.pdf"); plt.close(fig)
    print(json.dumps({"metrics":metrics,"outputs":["results.json","architecture.pdf","test_mse.pdf","validation_curve.pdf"]},indent=2))
if __name__=="__main__": main()
