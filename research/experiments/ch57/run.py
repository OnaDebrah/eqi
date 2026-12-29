"""C57-ATTN-01: synthetic attention-pooling and statistical baseline study."""
from __future__ import annotations
import json, os, sys
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR","/tmp/qie-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"evoquant/python"))
from evoquant.ml.trees import GradientBoosting
REPS,N,L=24,480,12
TRAIN,VAL=280,80
D=8

def generate(seed):
    rng=np.random.default_rng(seed); z=np.zeros(N); s=np.zeros(N,dtype=int); r=np.zeros(N)
    z[0]=rng.normal(); s[0]=rng.integers(0,2)
    for t in range(1,N):
        z[t]=.92*z[t-1]+np.sqrt(1-.92**2)*rng.normal()
        s[t]=s[t-1] if rng.random()<.95 else 1-s[t-1]
    for t in range(5,N):
        lag=1 if s[t-1]==1 else 5
        r[t]=.22*r[t-1]+.35*z[t-lag]+rng.normal(0,.72)
    x=np.column_stack([r,z+rng.normal(0,.65,N),s.astype(float),np.abs(r)])
    return x,r,z,s

def make_windows(x,r):
    origins=np.arange(L-1,N-1)
    seq=np.stack([x[t-L+1:t+1] for t in origins])
    return origins,seq.reshape(len(origins),-1),seq,r[origins+1]

def ridge(x,y,lam):
    a=np.column_stack([np.ones(len(x)),x]); p=np.eye(a.shape[1])*lam; p[0,0]=0
    b=np.linalg.solve(a.T@a+p,a.T@y)
    return lambda q:np.column_stack([np.ones(len(q)),q])@b

def sinusoidal(n,d):
    p=np.zeros((n,d))
    for pos in range(n):
        for i in range(d):
            rate=10000**(-2*(i//2)/d); p[pos,i]=np.sin(pos*rate) if i%2==0 else np.cos(pos*rate)
    return p

def init(seed,f,d):
    g=np.random.default_rng(seed)
    return [g.normal(0,1/np.sqrt(f),(f,d)),g.normal(0,1/np.sqrt(d),(d,d)),g.normal(0,1/np.sqrt(d),(d,d)),g.normal(0,1/np.sqrt(d),(d,d)),g.normal(0,.1,d),np.zeros(1)]

def attention_forward(x,params,pos,cache=False):
    E,Wq,Wk,Wv,wo,bo=params
    h=x@E+pos[None,:,:]
    q=h[:,-1,:]@Wq
    k=h@Wk; v=h@Wv
    score=np.sum(k*q[:,None,:],axis=2)/np.sqrt(D)
    score=score-score.max(axis=1,keepdims=True)
    a=np.exp(score); a=a/a.sum(axis=1,keepdims=True)
    c=np.sum(a[:,:,None]*v,axis=1)
    y=c@wo+bo
    if cache: return y,(h,q,k,v,a,c)
    return y

def attention_grads(x,y,params,pos):
    pred,ca=attention_forward(x,params,pos,True); h,q,k,v,a,c=ca
    e=pred-y; b=len(x); dy=2*e/b
    dwo=c.T@dy; dbo=np.array([dy.sum()]); dc=dy[:,None]*params[4][None,:]
    da=np.sum(dc[:,None,:]*v,axis=2)
    ds=a*(da-np.sum(a*da,axis=1,keepdims=True))
    dq=np.sum(ds[:,:,None]*k,axis=1)/np.sqrt(D)
    dk=ds[:,:,None]*q[:,None,:]/np.sqrt(D)
    dv=a[:,:,None]*dc[:,None,:]
    dWq=h[:,-1,:].T@dq
    dWk=np.einsum('blh,bld->hd',h,dk)
    dWv=np.einsum('blh,bld->hd',h,dv)
    dh=np.einsum('bld,hd->blh',dk,params[2])+np.einsum('bld,hd->blh',dv,params[3])
    dh[:,-1,:]+=dq@params[1].T
    dE=np.einsum('blf,blh->fh',x,dh)
    grads=[dE+2e-4*params[0],dWq+2e-4*params[1],dWk+2e-4*params[2],dWv+2e-4*params[3],dwo,dbo]
    return grads

def train_attention(x,y,xv,yv,seed,pos):
    p=init(seed,x.shape[2],D); m=[np.zeros_like(a) for a in p]; v=[np.zeros_like(a) for a in p]
    best=None; bestloss=np.inf; stale=0; losses=[]; step=0
    rng=np.random.default_rng(seed+17)
    for epoch in range(1,61):
        order=rng.permutation(len(x))
        for start in range(0,len(order),32):
            ix=order[start:start+32]; grads=attention_grads(x[ix],y[ix],p,pos); step+=1
            for j,g in enumerate(grads):
                m[j]=.9*m[j]+.1*g; v[j]=.999*v[j]+.001*g*g
                p[j]-=.001*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
        loss=float(np.mean((attention_forward(xv,p,pos)-yv)**2)); losses.append(loss)
        if loss<bestloss-1e-8: bestloss=loss; best=[a.copy() for a in p]; stale=0
        else: stale+=1
        if stale>=7: break
    return best,losses

def summary(a):
    a=np.asarray(a); se=a.std(ddof=1)/np.sqrt(len(a)); m=a.mean(); t=2.06866
    return {"mean":float(m),"sd":float(a.std(ddof=1)),"ci95":[float(m-t*se),float(m+t*se)]}

def main():
    rows=[]; trace=None; pos=sinusoidal(L,D)
    for rep in range(REPS):
        xraw,r,z,s=generate(570057+rep); origins,flat,seq,yraw=make_windows(xraw,r)
        tr=origins<TRAIN; va=(origins>=TRAIN)&(origins<TRAIN+VAL); te=origins>=TRAIN+VAL
        mu=xraw[:TRAIN].mean(0); sd=xraw[:TRAIN].std(0); sd[sd<1e-8]=1
        xseq=(seq-mu[None,None,:])/sd[None,None,:]
        xflat=xseq.reshape(len(seq),-1)
        ym=yraw[tr].mean(); ys=max(yraw[tr].std(),1e-8); y=(yraw-ym)/ys
        # Flat transforms are estimated only from training windows.
        fm=xflat[tr].mean(0); fs=xflat[tr].std(0); fs[fs<1e-8]=1; xf=(xflat-fm)/fs
        ridge_models=[]
        for lam in (.1,1.,10.):
            f=ridge(xf[tr],y[tr],lam); ridge_models.append((np.mean((f(xf[va])-y[va])**2),lam,f))
        _,rlam,fr=min(ridge_models,key=lambda q:q[0])
        q,curve=train_attention(xseq[tr],y[tr],xseq[va],y[va],570157+rep,pos)
        gb=GradientBoosting(n_trees=40,learning_rate=.05,max_depth=2,min_samples_leaf=10,subsample=1,bins=24,seed=570057+rep)
        gb.fit(xf[tr],y[tr]); gs=[(np.mean((gb.predict(xf[va],n_trees=k)-y[va])**2),k) for k in (10,20,40)]
        _,nt=min(gs,key=lambda q:q[0])
        ar=[]
        for t in origins: ar.append([r[t-j+1] for j in range(1,6)])
        ar=np.asarray(ar); ar=(ar-ym)/ys
        fa=ridge(ar[tr],y[tr],1e-8)
        pred={"zero":np.zeros(te.sum()),"ar5":fa(ar[te]),"ridge":fr(xf[te]),"attention":attention_forward(xseq[te],q,pos),"boost":gb.predict(xf[te],n_trees=nt)}
        row={"replication":rep,"selected_lambda":rlam,"selected_trees":nt,"attention_epochs":len(curve)}
        for name,predv in pred.items(): row[name+"_mse"]=float(np.mean((predv-y[te])**2))
        for name in ("ar5","ridge","boost"): row["attention_minus_"+name]=row["attention_mse"]-row[name+"_mse"]
        row["attention_corr"]=float(np.corrcoef(pred["attention"],y[te])[0,1]); rows.append(row)
        if rep==0: trace=(curve,r,z,s,origins[te])
    keys=["zero_mse","ar5_mse","ridge_mse","attention_mse","boost_mse","attention_minus_ar5","attention_minus_ridge","attention_minus_boost","attention_corr"]
    metrics={k:summary([row[k] for row in rows]) for k in keys}
    (OUT/"results.json").write_text(json.dumps({"experiment_id":"C57-ATTN-01","status":"executed","replications":REPS,"metrics":metrics,"runs":rows},indent=2)+"\n")
    tab={"zero":"zero_mse","ar5":"ar5_mse","ridge":"ridge_mse","attention":"attention_mse","boost":"boost_mse","attn_ar5":"attention_minus_ar5","attn_ridge":"attention_minus_ridge","attn_boost":"attention_minus_boost"}
    for k,v in tab.items():
        a=metrics[v]; (OUT/f"table_{k}.tex").write_text(f"{a['mean']:.4f} [{a['ci95'][0]:.4f}, {a['ci95'][1]:.4f}]\n")
    t=np.arange(100); fig,ax=plt.subplots(figsize=(7.4,4)); ax.plot(t,trace[2][:100],label="latent state (unobserved)"); ax.plot(t,trace[1][:100],label="return",alpha=.75); ax.step(t,trace[3][:100],label="lag selector",where="post",alpha=.65); ax.set(xlabel="Time step",title="C57-ATTN-01 synthetic switching-lag process"); ax.legend(frameon=False,ncol=2); fig.tight_layout(); fig.savefig(OUT/"process.pdf"); plt.close(fig)
    names=["Zero","AR(5)","Ridge ARX","Attention","Boosting"]; ks=["zero_mse","ar5_mse","ridge_mse","attention_mse","boost_mse"]
    fig,ax=plt.subplots(figsize=(7.5,4.2)); ax.bar(names,[metrics[k]["mean"] for k in ks],yerr=[metrics[k]["sd"] for k in ks],capsize=3,color=["#9ca3af","#7c94b8","#95a8c7","#69558d","#83a99b"]); ax.set(ylabel="Chronological test MSE (standardized)",title="C57-ATTN-01 across 24 replications"); ax.tick_params(axis="x",rotation=10); fig.tight_layout(); fig.savefig(OUT/"test_mse.pdf"); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.2,4)); ax.plot(np.arange(1,len(trace[0])+1),trace[0],color="#69558d"); ax.set(xlabel="Epoch",ylabel="Validation MSE",title="Attention encoder early-stopping trace"); fig.tight_layout(); fig.savefig(OUT/"validation.pdf"); plt.close(fig)
    print(json.dumps(metrics,indent=2))
if __name__=="__main__": main()
