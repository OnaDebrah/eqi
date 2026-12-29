"""Execute the prespecified Chapter 22 synthetic studies and generate artifacts."""
from pathlib import Path
import csv, hashlib, json, platform, subprocess, sys
from datetime import datetime, timezone
import numpy as np
import scipy
from scipy.optimize import minimize, least_squares
from scipy.stats import t as student_t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from evoquant.pricing.volatility import garch_filter, bsm_call, merton_call, heston_call, implied_vol, sabr_iv
from evoquant.provenance import git
ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight'})

def csvwrite(name, rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def plot_save(fig,name):
    fig.savefig(OUT/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None}); plt.close(fig)

def table(name, headers, rows, fmt):
    text='\\begin{tabular}{'+fmt+'}\\toprule\n'+' & '.join(headers)+' \\\\\\midrule\n'
    text+='\n'.join(' & '.join(map(str,row))+' \\\\' for row in rows)
    text+='\n\\bottomrule\\end{tabular}\n'
    (OUT/(name+'.tex')).write_text(text)

# 48 independent datasets, three starts each; frozen fitted parameters.
forecast=[]; fits=[]; example=None
for generator in ['iid','garch']:
    for rep in range(24):
        rng=np.random.default_rng((22000 if generator=='iid' else 23000)+rep)
        z=rng.standard_normal(2500); h=np.empty(2500); e=np.empty(2500); state=.0001
        for i in range(2500):
            h[i]=state; e[i]=np.sqrt(state)*z[i]
            state=.000002+.08*e[i]**2+.90*state if generator=='garch' else .0001
        e=e[500:]; h=h[500:]; train=e[:1000]*100; h0=float(np.mean(train**2))
        def objective(x):
            omega,alpha,beta=x
            if omega<=0 or alpha<0 or beta<0 or alpha+beta>=.9999: return 1e10
            v=garch_filter(train,omega,alpha,beta,h0)[:-1]
            return float(.5*np.mean(np.log(v)+train**2/v))
        results=[]
        for start,(a,b) in enumerate([(.05,.90),(.10,.80),(.15,.70)]):
            res=minimize(objective,[h0*(1-a-b),a,b],method='SLSQP',
                bounds=[(1e-8,10),(0,.999),(0,.999)],
                constraints=[{'type':'ineq','fun':lambda x:.9998-x[1]-x[2]}],
                options={'maxiter':300,'ftol':1e-9})
            fits.append(dict(generator=generator,rep=rep,start=start,success=bool(res.success),
                objective=float(res.fun),omega=float(res.x[0])/10000,alpha=float(res.x[1]),beta=float(res.x[2]),message=str(res.message)))
            if res.success and np.isfinite(res.fun): results.append(res)
        if not results: raise RuntimeError(f'No successful fit: {generator}/{rep}')
        best=min(results,key=lambda x:x.fun); om,a,b=best.x
        g=garch_filter(e*100,om,a,b,h0)[:-1]/10000
        ew=np.empty(2000); ew[0]=h0/10000
        for i in range(1,2000): ew[i]=.94*ew[i-1]+.06*e[i-1]**2
        for name,estimate in [('Constant',np.full(2000,h0/10000)),('EWMA',ew),('GARCH',g),('Oracle',h)]:
            ratio=estimate[1000:]/h[1000:]
            loss=np.log(ratio)+1/ratio-1
            forecast.append(dict(generator=generator,rep=rep,model=name,mean_loss=float(loss.mean())))
        if generator=='garch' and rep==0: example=(h[1000:],g[1000:],ew[1000:])
csvwrite('forecasts.csv',forecast); csvwrite('garch_fits.csv',fits)
summary=[]
for gen in ['iid','garch']:
    for model in ['Constant','EWMA','GARCH','Oracle']:
        a=np.array([r['mean_loss'] for r in forecast if r['generator']==gen and r['model']==model])
        margin=student_t.ppf(.975,23)*a.std(ddof=1)/np.sqrt(24)
        summary.append(dict(generator=gen,model=model,mean=float(a.mean()),lower=float(a.mean()-margin),upper=float(a.mean()+margin)))
csvwrite('forecast_summary.csv',summary)
table('forecast_table',['Generator','Forecast','Mean loss','95\\% MC interval'],
    [[r['generator'],r['model'],f"{r['mean']:.5f}",f"[{r['lower']:.5f}, {r['upper']:.5f}]"] for r in summary],'llrr')
fig,ax=plt.subplots(figsize=(6,2.7))
for v,label,style in zip(example,['True conditional','Fitted GARCH','EWMA'],['-','--',':']):
    ax.plot(np.sqrt(252*v[:200])*100,label=label,linestyle=style,lw=1.2)
ax.set(xlabel='Synthetic evaluation day (first 200)',ylabel='Annualized volatility (%)'); ax.legend(ncol=3,fontsize=8)
plot_save(fig,'forecast')

prices=[]; max_quad=0
for maturity in [.25,1.,2.]:
    for strike in range(70,131,10):
        hc=heston_call(100,strike,maturity,.03,.01,2,.04,.4,-.7,.04)
        hf=heston_call(100,strike,maturity,.03,.01,2,.04,.4,-.7,.04,nodes=512,cutoff=300.)
        max_quad=max(max_quad,abs(hc-hf))
        mc, bound,n=merton_call(100,strike,maturity,.03,.01,.15,.6,-.1,.2)
        for name,value in [('BSM',float(bsm_call(100,strike,maturity,.03,.01,.2))),('Merton',mc),('Heston',hc)]:
            prices.append(dict(model=name,T=maturity,K=strike,price=value,
                iv=implied_vol(value,100,strike,maturity,.03,.01),
                numerical_diagnostic=bound if name=='Merton' else abs(hc-hf) if name=='Heston' else 0))
csvwrite('prices.csv',prices)
table('price_table',['$T$','Model','$K=80$','$K=100$','$K=120$'],
    [[f'{t:g}',model]+[f"{next(r['price'] for r in prices if r['model']==model and r['T']==t and r['K']==k):.5f}" for k in [80,100,120]] for t in [.25,1.,2.] for model in ['BSM','Merton','Heston']],'llrrr')
fig,axes=plt.subplots(1,3,figsize=(6.3,2.5),sharey=True)
for ax,t in zip(axes,[.25,1.,2.]):
    for model,style in zip(['BSM','Merton','Heston'],['-','--',':']):
        rows=[r for r in prices if r['T']==t and r['model']==model]
        ax.plot([r['K'] for r in rows],[r['iv']*100 for r in rows],style,label=model)
    ax.set(title=f'T = {t:g} years',xlabel='Strike (currency)')
axes[0].set_ylabel('BSM implied volatility (%)'); axes[1].legend(fontsize=8)
plot_save(fig,'smiles')

simulation=[]
ref=float(heston_call(100,100,1,.03,.01,2,.04,.4,-.7,.04,nodes=512,cutoff=300.))
for steps in [32,128,512]:
    rng=np.random.default_rng(24000+steps); dt=1/steps; m=40000
    x=np.full(m,np.log(100.)); v=np.full(m,.04); negative=0
    for _ in range(steps):
        z1=rng.standard_normal(m); z2=rng.standard_normal(m); pos=np.maximum(v,0)
        x+=(.03-.01-.5*pos)*dt+np.sqrt(pos*dt)*z1
        v+=2*(.04-pos)*dt+.4*np.sqrt(pos*dt)*(-.7*z1+np.sqrt(1-.7**2)*z2)
        negative+=int(np.sum(v<0))
    stock=np.exp(x); payoff=np.exp(-.03)*np.maximum(stock-100,0)
    mean=float(payoff.mean()); se=float(payoff.std(ddof=1)/np.sqrt(m))
    simulation.append(dict(steps=steps,paths=m,mean=mean,se=se,lower=mean-1.96*se,upper=mean+1.96*se,
        reference=ref,error=mean-ref,discounted_stock=float(np.mean(stock)*np.exp(-.03)),
        stock_se=float(stock.std(ddof=1)*np.exp(-.03)/np.sqrt(m)),negative_fraction=negative/(m*steps)))
csvwrite('simulation.csv',simulation)
table('simulation_table',['Steps','Call','MC s.e.','Error','Negative states'],
    [[r['steps'],f"{r['mean']:.5f}",f"{r['se']:.5f}",f"{r['error']:+.5f}",f"{100*r['negative_fraction']:.3f}\\%"] for r in simulation],'rrrrr')

true=np.array([2,.04,.4,-.7,.04]); maturities=[.25,1.,2.]
def surface(x,strikes,nodes=256,cutoff=200.):
    return np.concatenate([heston_call(100,np.array(strikes),t,.03,.01,*x,nodes=nodes,cutoff=cutoff) for t in maturities])
target=surface(true,[80,90,100,110,120],512,300.)
held=surface(true,[85,95,105,115],512,300.)
cal=[]; cal_quotes=[]
for perturbed in [False,True]:
    quote=target+(np.where(np.arange(15)%2==0,1,-1)*.01 if perturbed else 0)
    for i,(base,observed) in enumerate(zip(target,quote)):
        cal_quotes.append(dict(perturbed=perturbed,T=maturities[i//5],K=[80,90,100,110,120][i%5],base=float(base),observed=float(observed)))
    for start,x in enumerate([[1,.03,.3,-.4,.03],[3,.07,.7,-.8,.07],[.5,.1,.5,-.2,.1]]):
        res=least_squares(lambda p:surface(p,[80,90,100,110,120])-quote,x,
            bounds=([.2,.01,.1,-.95,.01],[5,.12,.9,-.05,.12]),
            max_nfev=150,xtol=1e-9,ftol=1e-9,gtol=1e-9)
        singular=np.linalg.svd(res.jac,compute_uv=False)
        cal.append(dict(perturbed=perturbed,start=start,success=bool(res.success),status=int(res.status),
            nfev=int(res.nfev),train_rmse=float(np.sqrt(np.mean(res.fun**2))),
            holdout_rmse=float(np.sqrt(np.mean((surface(res.x,[85,95,105,115])-held)**2))),
            kappa=float(res.x[0]),theta=float(res.x[1]),xi=float(res.x[2]),rho=float(res.x[3]),v0=float(res.x[4]),
            jacobian_condition=float(singular[0]/singular[-1]),singular_values=';'.join(map(str,singular))))
csvwrite('calibration.csv',cal); csvwrite('calibration_quotes.csv',cal_quotes)
table('calibration_table',['Quotes/start','$\\kappa$','$\\theta$','$\\xi$','$\\rho$','$v_0$','Test RMSE'],
    [[('Perturbed' if r['perturbed'] else 'Exact')+f"/{r['start']+1}"]+[f"{r[k]:.5f}" for k in ['kappa','theta','xi','rho','v0','holdout_rmse']] for r in cal],'lrrrrrr')
fig,ax=plt.subplots(figsize=(6,2.6))
k=np.linspace(.015,.05,101)
for nu,style in zip([0,.4,.8],['-','--',':']):
    ax.plot(k*100,[100*sabr_iv(.03,x,1,.03,.5,-.4,nu) for x in k],style,label=f'nu = {nu:g}')
ax.set(xlabel='Synthetic rate strike (%)',ylabel='Black implied volatility (%)'); ax.legend()
plot_save(fig,'sabr')
# Illustrative graph specified analytically; not empirical observations.
fig,ax=plt.subplots(figsize=(6,2.6))
for p,style in zip([.80,.95,.99],['-','--',':']):
    horizon=np.arange(1,101)
    ax.plot(horizon,.0001+p**(horizon-1)*(.0004-.0001),style,label=f'alpha + beta = {p:.2f}')
ax.set(xlabel='Forecast horizon (daily periods)',ylabel='Conditional variance'); ax.legend(fontsize=8)
plot_save(fig,'persistence')

metrics={'max_heston_quadrature_difference':max_quad,'heston_atm_reference':ref,
    'garch_start_failures':sum(not r['success'] for r in fits),
    'calibration_failures':sum(not r['success'] for r in cal),
    'garch_worked_h':[float(v) for v in garch_filter([.02,-.01,0],.000002,.08,.9,.0001)],
    'sabr_atm_example':sabr_iv(.03,.03,1,.03,.5,-.4,.4)}
(OUT/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
inputs=[OUT/'run.py',OUT/'protocol.md',ROOT/'evoquant/python/evoquant/pricing/volatility.py']
outputs=sorted(p for p in OUT.iterdir() if p.suffix in ['.csv','.pdf','.tex'] or p.name=='metrics.json')
hashfile=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
manifest={'run_utc':datetime.now(timezone.utc).isoformat(),'git_head':git("rev-parse", "HEAD"),
    'worktree_status':git("status", "--short"),
    'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'matplotlib':matplotlib.__version__,
    'platform':platform.platform(),'machine':platform.machine(),'processor':platform.processor(),
    'command':'PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch22/run.py',
    'inputs':{str(p.relative_to(ROOT)):hashfile(p) for p in inputs},'outputs':{str(p.relative_to(ROOT)):hashfile(p) for p in outputs}}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(metrics,indent=2))
print('Completed all prespecified trials.')
