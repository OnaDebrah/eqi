"""Render report tables and figures from archived C56-TEMP-01 results."""
import json, os
os.environ.setdefault("MPLCONFIGDIR","/tmp/qie-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
OUT=Path(__file__).resolve().parent
obj=json.loads((OUT/"results.json").read_text()); metrics=obj["metrics"]
table_map={"zero":"naive_zero_mse","ar5":"ar5_mse","ridge":"ridge_arx_mse","rnn":"rnn_mse","boost":"boost_mse","rnn_ar5":"rnn_minus_ar5","rnn_ridge":"rnn_minus_ridge_arx","rnn_boost":"rnn_minus_boost"}
for stem,key in table_map.items():
    z=metrics[key]; (OUT/f"table_{stem}.tex").write_text(f"{z['mean']:.4f} [{z['ci95'][0]:.4f}, {z['ci95'][1]:.4f}]\n")
fig,axs=plt.subplots(1,3,figsize=(10,3.8))
axs[0].set_title("Causal convolution")
for t in range(5): axs[0].scatter(t,0,s=110,color="#91a7c7"); axs[0].text(t,-.28,fr"$x_{{{t}}}$",ha="center")
axs[0].scatter(5,1,s=150,color="#69558d"); axs[0].text(5,1.3,"$y_5$",ha="center")
for t in range(5): axs[0].plot([t,5],[0,1],color="#aaa",lw=.8)
axs[1].set_title("Recurrent state")
for t in range(4):
    axs[1].scatter(t,0,s=115,color="#91a7c7"); axs[1].scatter(t,1,s=115,color="#69558d")
    axs[1].text(t,-.3,fr"$x_{{{t}}}$",ha="center"); axs[1].text(t,1.3,fr"$h_{{{t}}}$",ha="center")
    if t: axs[1].annotate("",(t,1),(t-1,1),arrowprops={"arrowstyle":"->","color":"#777"})
    axs[1].annotate("",(t,1),(t,0),arrowprops={"arrowstyle":"->","color":"#777"})
axs[2].set_title("Gated memory")
for y,label,color in ((.8,"forget", "#dce4f1"),(.3,"write","#e5deef"),(-.2,"expose","#dcebe3")):
    axs[2].text(2.6,y,label,ha="center",bbox={"boxstyle":"round","fc":color})
axs[2].annotate("cell state",(2.6,1.0),(2.6,1.3),arrowprops={"arrowstyle":"->"},ha="center")
for ax in axs: ax.set_xlim(-.5,5.7); ax.set_ylim(-.6,1.6); ax.axis("off")
fig.tight_layout(); fig.savefig(OUT/"architecture.pdf"); plt.close(fig)
# Kernel size 2 with dilations 1, 2 and 4: the last output sees eight inputs.
fig,ax=plt.subplots(figsize=(7.8,3.6)); ds=[1,2,4]; T=8; used={3:{T-1}}
for layer in (3,2,1):
    below=set()
    for t in used[layer]:
        for s in (t,t-ds[layer-1]):
            below.add(s); ax.plot([s,t],[layer-1,layer],color="#69558d",lw=1.3,zorder=1)
    used[layer-1]=below
for layer in range(4):
    for t in range(T):
        on=t in used[layer]; ax.scatter(t,layer,s=130,zorder=2,color=("#69558d" if layer==3 else "#91a7c7") if on else "white",edgecolor="#69558d" if on else "#c4c8d0")
ax.text(T-1+.35,3,"output",va="center")
ax.set(xlim=(-.5,T+.6),ylim=(-.4,3.45),xlabel="Causal input time",title="Dilated layers expand the temporal receptive field")
ax.set_xticks(range(T),[f"$t-{T-1-t}$" if t<T-1 else "$t$" for t in range(T)]); ax.set_yticks(range(4),["Input"]+[f"Dilation {d}" for d in ds])
fig.tight_layout(); fig.savefig(OUT/"receptive_field.pdf"); plt.close(fig)
print("Wrote table fragments and architecture/receptive-field figures from archived results.")
