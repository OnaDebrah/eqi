from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm,t
p=Path(__file__).resolve().parent
r=json.loads((p/'results/results.json').read_text()); (p/'figures').mkdir(exist_ok=True)
x=np.linspace(0,8,400); fig,ax=plt.subplots(figsize=(5.4,3.3)); ax.semilogy(x,norm.sf(x),label='Normal'); ax.semilogy(x,t.sf(x/np.sqrt(.6),5),label='Standardized Student-t(5)'); ax.set(xlabel='Loss threshold',ylabel='Survival probability'); ax.legend(); fig.tight_layout(); fig.savefig(p/'figures/tails.pdf'); plt.close(fig)
fig,ax=plt.subplots(figsize=(5.4,3.3)); k=list(r['tail']); x=np.arange(4); ax.bar(x-.18,[r['tail'][i]['rmse'][0] for i in k],.36,label='VaR'); ax.bar(x+.18,[r['tail'][i]['rmse'][1] for i in k],.36,label='ES'); ax.set_xticks(x,['Gaussian','t oracle','Empirical','GPD']); ax.set_ylabel('RMSE'); ax.legend(); fig.tight_layout(); fig.savefig(p/'figures/rmse.pdf'); plt.close(fig)
