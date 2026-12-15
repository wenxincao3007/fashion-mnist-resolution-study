"""Render figures from the shareable results without raw data or checkpoints."""
import json
import sys
from pathlib import Path
import train
import matplotlib.pyplot as plt
import numpy as np
import torch
from resolution_study import MODELS, RESOLUTIONS, resize_roundtrip

out = Path(sys.argv[1])
record = json.loads((out/"metrics/metrics.json").read_text())
groups = [[r for r in record["runs"] if r["model"]==m] for m in MODELS]
names = ["MLP","CNN","Mix","A14","A7"]
colors = ["#60558f","#ce5625","#007971","#326ab4","#ac7814"]
plt.rcParams.update({"axes.spines.right":False,"axes.spines.top":False,"font.size":10})

def save(fig,key):
    fig.savefig(out/"figures"/(key+".png"),dpi=200,bbox_inches="tight")
    plt.close(fig)

for key,metric,label in [("loss","train_loss","Training loss"),("validation","val_accuracy","Clean validation accuracy (%)")]:
    fig,ax = plt.subplots(figsize=(8,3),layout="constrained")
    for name,g,c in zip(names,groups,colors):
        y = np.array([[h[metric] for h in r["training"]["history"]] for r in g])*(100 if key=="validation" else 1)
        ax.plot(range(1,11),y.mean(0),".-",label=name,color=c)
    ax.set(xlabel="Epoch",ylabel=label,xticks=range(1,11))
    ax.legend(ncol=5,fontsize=9)
    ax.grid(axis="y",alpha=.2)
    save(fig,key)

for key,indices,sizes in [("baseline",[0,1,2],[28,14,7]),("ablation",[1,3,4,2],[28,14,7]),("transfer",[0,1,3,4,2],RESOLUTIONS)]:
    fig,ax = plt.subplots(figsize=(8,3.35),layout="constrained")
    for i in indices:
        y = np.array([[r["tests"][str(n)]["test_macro_f1"] for n in sizes] for r in groups[i]])*100
        x = np.arange(len(sizes))
        if key=="transfer":
            ax.errorbar(x,y.mean(0),yerr=y.std(0,ddof=1),label=names[i],color=colors[i],marker="os^Dv"[i],capsize=3)
        else:
            pos=x+(.8/len(indices))*(indices.index(i)-(len(indices)-1)/2)
            ax.bar(pos,y.mean(0),width=.76/len(indices),yerr=y.std(0,ddof=1),capsize=2,label=names[i],color=colors[i])
    ax.set(xticks=x,xticklabels=[str(n)+("*" if n in (21,10,5) else "") for n in sizes],
           ylim=(0,100),ylabel="Macro F1 (%)",xlabel="Intermediate side (pixels)"+("     * Unseen during training" if key=="transfer" else ""))
    ax.legend(loc="lower left",ncol=len(indices),fontsize=9)
    ax.grid(axis="y",alpha=.2)
    save(fig,key)

labels = record["config"]["classes"]
fig,axes = plt.subplots(1,2,figsize=(11,5),layout="constrained")
rec = []
for i,ax in enumerate(axes,1):
    a = np.mean([r["tests"]["14"]["confusion_matrix"] for r in groups[i]],0)/10
    rec.append(a.diagonal())
    ax.imshow(a,vmin=0,vmax=100,cmap="Blues")
    ax.set(xticks=range(10),yticks=range(10),xticklabels=labels,yticklabels=labels,title=names[i]+" at 14 px",xlabel="Predicted",ylabel="True")
    ax.tick_params(axis="x",rotation=65)
    for (j,k),v in np.ndenumerate(a):
        if v>=.05:
            ax.text(k,j,f"{v:.1f}",ha="center",va="center",color="white" if v>55 else "black",fontsize=8)
save(fig,"confusion")
fig,ax = plt.subplots(figsize=(8,3.25),layout="constrained")
delta = rec[1]-rec[0]
bars = ax.barh(labels,delta,color=[colors[2] if d>=0 else colors[1] for d in delta])
ax.bar_label(bars,fmt="%+.1f",padding=4)
ax.set(xlabel="Recall change at 14 px (Mix minus CNN, percentage points)",xlim=(min(delta)-6,max(delta)+7))
ax.axvline(0,lw=.8,color="black")
save(fig,"recall")

cases = json.loads((out/"cases/examples.json").read_text())
if cases:
    fig,axes = plt.subplots(1,len(cases),figsize=(8,2.65),layout="constrained",squeeze=False)
    for ax,d in zip(axes.flat,cases):
        im = torch.tensor(d["pixels"]).float()[None,None]/255
        ax.imshow(resize_roundtrip(im,14)[0,0],cmap="gray",vmin=0,vmax=1,interpolation="nearest")
        ax.set(xticks=[],yticks=[],title=f'{d["kind"]} #{d["index"]}  /  {d["actual"]}',
               xlabel="CNN: "+d["predictions"]["CNN"]["14"]+"\nMix: "+d["predictions"][MODELS[2]]["14"])
    save(fig,"cases")
