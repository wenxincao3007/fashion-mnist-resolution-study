"""Evaluate the fixed checkpoints. No parameter fitting here."""
import csv
import json
import platform
import sys
from pathlib import Path
from statistics import mean, stdev
from importlib.metadata import version

import train
import torch
from torch.utils.data import DataLoader, TensorDataset
from resolution_study import MODELS, RESOLUTIONS, RUN_SEEDS, make_model, resize_roundtrip


def main(out):
    torch.set_num_threads(4)
    metrics = out/"metrics"
    runs = json.loads((metrics/"training.json").read_text())
    assert len(runs)==15 and {(r["model"],r["seed"]) for r in runs} == {(m,s) for m in MODELS for s in RUN_SEEDS}
    test = train.OfficialFashionMNIST(train.ROOT/"data",train=False)
    images = test.data.unsqueeze(1).float()/255
    batches = {n:DataLoader(TensorDataset(resize_roundtrip(images,n),test.targets),128) for n in RESOLUTIONS}
    pred = {}
    with (out/"logs/evaluation.log").open("w") as log:
        for r in runs:
            name,seed = r["model"],r["seed"]
            model = make_model(name,seed)
            model.load_state_dict(torch.load(out/"checkpoints"/r["checkpoint"],map_location="cpu",weights_only=True))
            r["tests"] = {}
            for n,loader in batches.items():
                t,y = train.test_model(model,loader,test.classes)
                r["tests"][str(n)] = t
                if seed==42:
                    pred[name,n] = y
                print(seed,name,n,t["test_accuracy"],t["test_macro_f1"],file=log,flush=True)
    labels = test.targets
    base,mix = MODELS[1:3]
    eligible = (labels==6)&(pred[base,28]==6)&(pred[base,14]!=6)
    cases = []
    for kind,mask in [("Recovered",eligible&(pred[mix,14]==6)),("Persistent",eligible&(pred[mix,14]!=6)),
                      ("New error",(labels==0)&(pred[base,14]==0)&(pred[mix,14]==6))]:
        ids = torch.where(mask)[0]
        if len(ids):
            i = ids[0].item()
            cases.append(dict(kind=kind,index=i,count=len(ids),actual=test.classes[labels[i]],
                              predictions={m:{str(n):test.classes[pred[m,n][i]] for n in RESOLUTIONS} for m in MODELS},
                              pixels=test.data[i].tolist()))
    (out/"cases/examples.json").write_text(json.dumps(cases,indent=2))
    config = dict(classes=test.classes,threads=4,device="cpu",python=platform.python_version(),
                  versions={k:version(k) for k in ["torch","torchvision","scikit-learn","matplotlib"]},
                  resolutions=RESOLUTIONS,seeds=RUN_SEEDS,split_seed=42,batch_size=128,epochs=10,
                  optimizer="Adam",lr=0.001,primary=14,metric="macro F1",sizes=[54000,6000,10000],
                  probabilities_28_14_7=dict(zip(MODELS,[[1,0,0],[1,0,0],[.5,.25,.25],[.5,.5,0],[.5,0,.5]])))
    (metrics/"metrics.json").write_text(json.dumps(dict(config=config,runs=runs),indent=2))
    scores = {(r["model"],r["seed"],int(n)):t for r in runs for n,t in r["tests"].items()}
    with (metrics/"summary.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["model","size","accuracy","accuracy_sd","macro_f1","f1_sd","drop_vs_clean","gain_vs_cnn","gain_sd","gain42","gain43","gain44"])
        for m in MODELS:
            for n in RESOLUTIONS:
                def values(model,size,key="test_macro_f1"):
                    return [scores[model,s,size][key] for s in RUN_SEEDS]
                a,b = values(m,n,"test_accuracy"),values(m,n)
                gains = [x-y for x,y in zip(b,values(base,n))]
                w.writerow([m,n,mean(a),stdev(a),mean(b),stdev(b),mean(values(m,28))-mean(b),mean(gains),stdev(gains),*gains])


if __name__=="__main__":
    main(Path(sys.argv[1]))
