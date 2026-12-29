"""C56-TEMP-01: paired synthetic temporal forecast comparison."""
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
REPS,N,L=30,600,12
TRAIN,VAL=360,120
GRID=(.01,.1,1.,10.)

def generate(seed):
    rng=np.random.default_rng(seed); z=np.zeros(N); r=np.zeros(N)
    z[0]=rng.normal()
    for t in range(1,N): z[t]=.94*z[t-1]+np.sqrt(1-.94**2)*rng.normal()
    for t in range(2,N): r[t]=.15*r[t-1]+.10*r[t-2]+.38*z[t-1]+rng.normal(0,.9)
    x=np.column_stack([r,z+rng.normal(0,.7,N),np.abs(r),rng.normal(size=N)])
    return x,r,z

def windows(x,r):
    ids=np.arange(L-1,N-1)
    xx=np.stack([x[t-L+1:t+1].reshape(-1) for t in ids])
    yy=r[ids+1]
    return ids,xx,yy

def ridge_fit(x,y,lam):
    a=np.column_stack([np.ones(len(x)),x]); pen=np.eye(a.shape[1])*lam; pen[0,0]=0
    b=np.linalg.solve(a.T@a+pen,a.T@y)
    return lambda z:np.column_stack([np.ones(len(z)),z])@b

def init(seed,d,h):
    rng=np.random.default_rng(seed)
    return [rng.normal(0,np.sqrt(1/d),(h,d)),rng.normal(0,np.sqrt(1/h),(h,h)),np.zeros(h),rng.normal(0,.1,h),np.zeros(1)]

def forward(x,q,cache=False):
    U,R,b,v,c=q; batch,steps,d=x.shape; h=np.zeros((batch,len(b))); hs=[]; prevs=[]
    for t in range(steps):
        prevs.append(h); h=np.tanh(x[:,t,:]@U.T+h@R.T+b); hs.append(h)
    y=h@v+c
    return (y.ravel(),hs,prevs) if cache else y.ravel()

def train_rnn(x,y,xv,yv,seed):
    hdim=12; q=init(seed,x.shape[2],hdim); m=[np.zeros_like(a) for a in q]; v2=[np.zeros_like(a) for a in q]
    best=None; bestloss=np.inf; patience=0; losses=[]; step=0
    for epoch in range(1,81):
        order=np.random.default_rng(seed+epoch).permutation(len(x))
        for start in range(0,len(order),32):
            ix=order[start:start+32]; xb=x[ix]; yb=y[ix,None]
            yp,hs,prevs=forward(xb,q,True); e=yp[:,None]-yb; dh=(2*e/len(ix))*q[3][None,:]
            gU=np.zeros_like(q[0]); gR=np.zeros_like(q[1]); gb=np.zeros_like(q[2])
            for t in range(x.shape[1]-1,-1,-1):
                ht=hs[t]; dz=dh*(1-ht*ht)
                gU+=dz.T@xb[:,t,:]; gR+=dz.T@prevs[t]; gb+=dz.sum(0); dh=dz@q[1]
            grads=[gU+2e-4*q[0],gR+2e-4*q[1],gb,(hs[-1].T@(2*e/len(ix))).ravel(),np.array([(2*e/len(ix)).sum()])]
            step+=1
            for j,g in enumerate(grads):
                m[j]=.9*m[j]+.1*g; v2[j]=.999*v2[j]+.001*g*g
                q[j]-=.001*(m[j]/(1-.9**step))/(np.sqrt(v2[j]/(1-.999**step))+1e-8)
        loss=float(np.mean((forward(xv,q)-yv)**2)); losses.append(loss)
        if loss<bestloss-1e-8: bestloss=loss; best=[a.copy() for a in q]; patience=0
        else: patience+=1
        if patience>=8: break
    return best,losses

def summarize(v):
    a=np.asarray(v); se=a.std(ddof=1)/np.sqrt(len(a)); m=a.mean(); return {"mean":float(m),"sd":float(a.std(ddof=1)),"ci95":[float(m-2.04523*se),float(m+2.04523*se)]}

def main():
    rows=[]; rep_fig=None
    for rep in range(REPS):
        xraw,r,z=generate(560056+rep); ids,Xraw,yraw=windows(xraw,r)
        tr=ids<TRAIN; va=(ids>=TRAIN)&(ids<TRAIN+VAL); te=ids>=TRAIN+VAL
        # Training-only transforms are applied to each lagged feature position.
        xm=Xraw[tr].mean(0); xs=Xraw[tr].std(0); xs[xs<1e-8]=1
        ym=yraw[tr].mean(); ys=max(yraw[tr].std(),1e-8)
        X=(Xraw-xm)/xs; y=(yraw-ym)/ys
        Xseq=X.reshape(-1,L,4)
        zero=np.zeros(te.sum())
        ar5=[]
        for row,t in enumerate(ids):
            ar5.append([r[t-j+1] for j in range(1,6)])
        ar5=np.asarray(ar5)
        # Ridge ARX: common complete 12 x 4 sequence window.
        ridge_cands=[]
        for lam in GRID:
            f=ridge_fit(X[tr],y[tr],lam); ridge_cands.append((np.mean((f(X[va])-y[va])**2),lam,f))
        _,rlam,fr=min(ridge_cands,key=lambda a:a[0])
        # AR(5) training target normalization is shared; return lags use matching scale.
        lag_scale=ys; lag_mean=ym
        Ar=(ar5-lag_mean)/lag_scale
        # AR(5) intercept is fitted directly; its forecast is the historical linear comparator.
        far=ridge_fit(Ar[tr],y[tr],1e-8)
        q,curve=train_rnn(Xseq[tr],y[tr],Xseq[va],y[va],560156+rep)
        gb=GradientBoosting(n_trees=80,learning_rate=.05,max_depth=2,min_samples_leaf=15,subsample=1,bins=32,seed=560056+rep)
        gb.fit(X[tr],y[tr]); gc=[(np.mean((gb.predict(X[va],n_trees=k)-y[va])**2),k) for k in (20,40,80)]
        _,ng=min(gc,key=lambda a:a[0])
        pr=forward(Xseq[te],q); preds={"naive_zero":zero,"ar5":far(Ar[te]),"ridge_arx":fr(X[te]),"rnn":pr,"boost":gb.predict(X[te],n_trees=ng)}
        actual=y[te]; row={"replication":rep,"selected_ridge_lambda":rlam,"selected_boost_trees":ng,"rnn_epochs":len(curve)}
        for name,p in preds.items(): row[name+"_mse"]=float(np.mean((p-actual)**2))
        for name in ("ar5","ridge_arx","boost"): row["rnn_minus_"+name]=row["rnn_mse"]-row[name+"_mse"]
        row["rnn_test_corr"]=float(np.corrcoef(pr,actual)[0,1]); rows.append(row)
        if rep==0: rep_fig=(curve,r,z,r[ids[te]+1],ids[te])
    keys=["naive_zero_mse","ar5_mse","ridge_arx_mse","rnn_mse","boost_mse","rnn_minus_ar5","rnn_minus_ridge_arx","rnn_minus_boost","rnn_test_corr"]
    metrics={k:summarize([x[k] for x in rows]) for k in keys}
    (OUT/"results.json").write_text(json.dumps({"experiment_id":"C56-TEMP-01","status":"executed","replications":REPS,"metrics":metrics,"runs":rows},indent=2)+"\n")
    table_map={"zero":"naive_zero_mse","ar5":"ar5_mse","ridge":"ridge_arx_mse","rnn":"rnn_mse","boost":"boost_mse","rnn_ar5":"rnn_minus_ar5","rnn_ridge":"rnn_minus_ridge_arx","rnn_boost":"rnn_minus_boost"}
    for stem,key in table_map.items():
        z=metrics[key]; (OUT/f"table_{stem}.tex").write_text(f"{z['mean']:.4f} [{z['ci95'][0]:.4f}, {z['ci95'][1]:.4f}]\n")
    fig,ax=plt.subplots(figsize=(7.8,4.5)); t=np.arange(100); ax.plot(t,rep_fig[2][:100],label="latent state z (unobserved)",lw=1.5); ax.plot(t,rep_fig[1][:100],label="return",alpha=.75); ax.set(xlabel="Time step",title="A dependent process: latent state and observed return"); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(OUT/"sequence_process.pdf"); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.8,4.4)); names=["Zero","AR(5)","Ridge ARX","RNN","Boosting"]; ks=["naive_zero_mse","ar5_mse","ridge_arx_mse","rnn_mse","boost_mse"]; ms=[metrics[k]["mean"] for k in ks]; sd=[metrics[k]["sd"] for k in ks]; ax.bar(names,ms,yerr=sd,capsize=3,color=["#9ca3af","#7c94b8","#95a8c7","#69558d","#83a99b"]); ax.set(ylabel="Chronological test MSE (standardized)",title="C56-TEMP-01 across 30 synthetic replications"); ax.tick_params(axis="x",rotation=10); fig.tight_layout(); fig.savefig(OUT/"test_mse.pdf"); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4)); ax.plot(np.arange(1,len(rep_fig[0])+1),rep_fig[0],color="#69558d"); ax.set(xlabel="Epoch",ylabel="Validation MSE",title="RNN training trace (replication 1)"); fig.tight_layout(); fig.savefig(OUT/"validation_curve.pdf"); plt.close(fig)
    # The two conceptual diagrams are drawn by render.py.
    print(json.dumps(metrics,indent=2))
if __name__=="__main__": main()
