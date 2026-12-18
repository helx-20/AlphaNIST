"""Compare pooled top decile with selecting the top decile separately by task."""
import json
import numpy as np
from pathlib import Path
from pair_report import summarize,TICKS,ROOT,TASKS


def main():
    results=[]
    report=json.loads(Path("pair_results.json").read_text())
    for i,t in enumerate(TICKS):
        data=[]
        counts={}
        for j,task in enumerate(TASKS):
            with np.load(ROOT/"pairs"/f"{20*i+j}.npz") as z:
                score=z["score"]
                ix=np.argsort(-score,kind="stable")[:len(score)//10]
                counts[task]=len(ix)
                data.append((z["out"],z["gaps"],score,ix))
        o,g,s=map(np.concatenate,zip(*(r[:3] for r in data)))
        assert summarize(o,g)==report[i]["all"]
        ids=np.concatenate([np.full(len(r[2]),j) for j,r in enumerate(data)])
        pooled=np.argsort(-s,kind="stable")[:len(s)//10]
        assert summarize(o[pooled],g[pooled])==report[i]["top10"]
        selected=[np.concatenate([r[k][r[3]] for r in data]) for k in (0,1)]
        results.append(dict(tick=t,by_task=summarize(*selected),counts=counts,
                            pooled_counts=dict(zip(TASKS,np.bincount(ids[pooled],minlength=20).tolist()))))
    Path("pair_task.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
