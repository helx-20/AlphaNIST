"""Post-hoc checks at fixed pre-action ticks, using only episodes still active."""
import json
from pathlib import Path
import numpy as np
from step_model import auc
from frozen_rollout import ROOT, TASKS, digest


def analyze(p,y,g):
    # Condition on task and initial reset family. Weight each cell by the
    # number of positive-negative pairs within it; omit cells without pairs.
    a,w=[],[]
    for c in np.unique(g):
        m=g==c
        n=int(y[m].sum())
        if 0<n<m.sum():
            a.append(auc(y[m],p[m]))
            w.append(n*(int(m.sum())-n))
    k=len(y)//10
    # Fractional tie handling at the 10% cutoff.
    boundary=np.partition(p,-k)[-k]
    high=p>boundary
    eq=p==boundary
    top=float(y[high].sum()+y[eq].sum()*(k-high.sum())/eq.sum())
    return dict(active=len(y),failures=int(y.sum()),auc=auc(y,p),
                cell_auc=float(np.average(a,weights=w)),cells=len(w),pairs=sum(w),
                high_n=k,high_rate=top/k,capture=top/y.sum(),mean_prediction=float(p.mean()))


def main():
    rows=[]
    manifest=json.loads(Path("scale_manifest.json").read_text())
    manifest={r["idx"]:r for r in manifest}
    assert sorted(manifest)==list(range(660))
    for j,task in enumerate(TASKS):
        bank=Path("shards/data")/str(640+j)/f"{task}_diag.npz"
        assert manifest[640+j]["bank"]==digest(bank)
        assert np.array_equal(np.load(bank)["family"],np.repeat(np.arange(5),200))
    for n in (12800,400000):
        for seed in (731,732,733):
            with np.load(ROOT/f"scale_{n}_{seed}.npz") as z:
                e,t,y,p=(z[k] for k in ("episode","tick","label","score"))
            assert np.array_equal(e[t==0],np.arange(20000))
            for tick in (0,10,20,40,80):
                m=t==tick
                assert len(np.unique(e[m]))==m.sum()
                # scale_collect uses build_banks sorted by family (200 per cell).
                rows.append(dict(size=n,seed=seed,tick=tick,**analyze(p[m],y[m],e[m]//200)))
    for tick in (0,10,20,40,80):
        for n in (12800,400000):
            r=[v for v in rows if v["tick"]==tick and v["size"]==n]
            print(n,tick,r[0]["active"],r[0]["failures"],r[0]["cells"],
                  *[round(np.mean([d[k] for d in r]),5) for k in ("auc","cell_auc","high_rate","capture","mean_prediction")])
    Path("scale_landmarks.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
