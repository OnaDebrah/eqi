"""Render teaching figures and table fragments from archived C57 results."""
import json, os
os.environ.setdefault("MPLCONFIGDIR","/tmp/qie-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
OUT=Path(__file__).resolve().parent
obj=json.loads((OUT/"results.json").read_text()); metrics=obj["metrics"]
tab={"zero":"zero_mse","ar5":"ar5_mse","ridge":"ridge_mse","attention":"attention_mse","boost":"boost_mse","attn_ar5":"attention_minus_ar5","attn_ridge":"attention_minus_ridge","attn_boost":"attention_minus_boost"}
for stem,key in tab.items():
    q=metrics[key]; (OUT/f"table_{stem}.tex").write_text(f"{q['mean']:.4f} [{q['ci95'][0]:.4f}, {q['ci95'][1]:.4f}]\n")
fig,ax=plt.subplots(figsize=(9,3.8)); ax.axis("off")
boxes=[(.03,.38,.16,.28,"Input tokens\n$X_t$"),(.25,.62,.14,.22,"Queries\n$Q=XW_Q$"),(.25,.31,.14,.22,"Keys\n$K=XW_K$"),(.25,.02,.14,.22,"Values\n$V=XW_V$"),(.49,.48,.19,.3,"Scaled scores\n"+r"$QK^T/\sqrt{d_k}$"),(.73,.48,.12,.3,"Softmax\nweights"),(.88,.16,.1,.4,"Weighted\nvalues\n$AV$" )]
from matplotlib.patches import FancyBboxPatch
for x,y,w,h,label in boxes:
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.02",fc="#eeeaf5" if x<.45 else "#e5edf5",ec="#5d4b7f",lw=1.1)); ax.text(x+w/2,y+h/2,label,ha="center",va="center",fontsize=9)
def arrow(a,b): ax.annotate("",xy=b,xytext=a,arrowprops={"arrowstyle":"->","lw":1.2,"color":"#65577d"})
arrow((.19,.55),(.25,.73)); arrow((.19,.51),(.25,.42)); arrow((.19,.46),(.25,.13)); arrow((.39,.73),(.49,.65)); arrow((.39,.42),(.49,.6)); arrow((.68,.62),(.73,.62)); arrow((.39,.13),(.88,.28)); arrow((.85,.56),(.88,.48))
ax.text(.5,.94,"Attention compares query-key compatibility, then mixes values",ha="center",fontsize=12,weight="bold"); fig.tight_layout(); fig.savefig(OUT/"attention_flow.pdf"); plt.close(fig)
fig,ax=plt.subplots(figsize=(4.8,4.2)); n=12; mask=np.triu(np.ones((n,n)),k=1); ax.imshow(mask,cmap=matplotlib.colors.ListedColormap(["#d9e8f4","#63527c"]),origin="lower"); ax.set(xlabel="Key position",ylabel="Query position",title="Causal mask: future positions blocked"); ax.set_xticks([0,5,11]); ax.set_yticks([0,5,11]); fig.tight_layout(); fig.savefig(OUT/"causal_mask.pdf"); plt.close(fig)
L=np.arange(64,4097,64); fig,ax=plt.subplots(figsize=(7,4)); ax.plot(L,L**2,label=r"Dense attention: $L^2$",color="#69558d"); ax.plot(L,L*np.log2(L),label=r"Illustrative sparse scaling: $L\log_2 L$",color="#6b9b8a"); ax.set(xlabel="Sequence length $L$",ylabel="Relative operation count (arbitrary units)",title="Attention cost grows rapidly with context length"); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(OUT/"complexity.pdf"); plt.close(fig)
