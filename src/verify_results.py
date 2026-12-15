"""Audit the published metrics independently of the training environment."""
import csv
import json
import sys
from pathlib import Path
import numpy as np

out = Path(sys.argv[1])
data = json.loads((out/"metrics/metrics.json").read_text())
runs = data["runs"]
names = ["MLP","CNN","CNN + augmentation","CNN-A14","CNN-A7"]
seeds = [42,43,44]
sizes = ["28","21","14","10","7","5"]
assert len(runs)==15 and {(r["model"],r["seed"]) for r in runs}=={(m,s) for m in names for s in seeds}
scores = {}
for r in runs:
    t = r["training"]
    h = t["history"]
    assert [x["epoch"] for x in h]==list(range(1,11))
    best = max(h,key=lambda x:(x["val_accuracy"],-x["val_loss"]))
    assert (best["epoch"],best["val_accuracy"])==(t["best_epoch"],t["best_val_accuracy"])
    assert set(r["tests"])==set(sizes)
    for n,v in r["tests"].items():
        a = np.asarray(v["confusion_matrix"])
        assert a.shape==(10,10) and (a>=0).all() and (a.sum(1)==1000).all()
        tp = a.diagonal()
        p = tp/np.maximum(a.sum(0),1)
        recall = tp/1000
        f = 2*tp/(1000+a.sum(0))
        for i,c in enumerate(data["config"]["classes"]):
            np.testing.assert_allclose([v["per_class"][c][k] for k in ("precision","recall","f1-score")],[p[i],recall[i],f[i]])
        acc = tp.sum()/10000
        np.testing.assert_allclose([v["test_accuracy"],v["test_macro_f1"]],[acc,f.mean()])
        scores[r["model"],n,r["seed"]] = acc,f.mean()
rows = list(csv.DictReader((out/"metrics/summary.csv").open()))
assert len(rows)==30 and {(r["model"],r["size"]) for r in rows}=={(m,n) for m in names for n in sizes}
for row in rows:
    m,n = row["model"],row["size"]
    def get(model,size):
        return np.array([scores[model,size,s] for s in seeds]).T
    a,b = get(m,n)
    gain = b-get("CNN",n)[1]
    expected = [a.mean(),a.std(ddof=1),b.mean(),b.std(ddof=1),get(m,"28")[1].mean()-b.mean(),
                gain.mean(),gain.std(ddof=1),*gain]
    np.testing.assert_allclose(list(map(float,list(row.values())[2:])),expected,atol=1e-12)
for key in ["loss","validation","baseline","ablation","transfer","confusion","recall","cases"]:
    assert (out/"figures"/(key+".png")).read_bytes().startswith(b"\x89PNG")
print("OK: 15 runs, 150 epochs, 90 matrices, 900 class scores, 30 summary rows and 8 figures")
