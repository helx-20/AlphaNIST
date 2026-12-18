"""Primary outcome: unweighted failed branches per fixed total step budget."""
import json
from pathlib import Path
import numpy as np
from reset_mid import ROOT,TASKS,REPEATS,config
from split_report import read,WIDTH,GROUPS
from large_report import contrast,summarize


def audit():
    rows=[set(),set()]
    for rep in range(REPEATS):
        folder,seed=config(rep)
        for j,task in enumerate(TASKS):
            base=ROOT/folder
            with np.load(base/f"{task}_plain.npz") as a,np.load(base/f"{task}_we.npz") as b:
                for key in ("score","q","initial","model","bank","net","seed"):
                    assert np.array_equal(a[key],b[key])
                c=a["score"]
                x=np.exp(3*(c-c.max()))
                q=.2/1000+.8*x/x.sum()
                assert np.array_equal(q,a["q"])
                m=WIDTH*GROUPS
                draws=np.random.default_rng(seed+j+100).choice(1000,size=(376,m),p=q)
                assert np.array_equal(draws,a["initial"])
                for k,z in enumerate((a,b)):
                    ev=z["events"]
                    assert np.all(ev[:,4:7].sum(1)==1)
                    ids=ev[(ev[:,4]==0)&(ev[:,7]==0),1].astype(int)
                    rows[k].update((task,int(r)) for r in draws.flat[ids])
    return dict(reset=len(rows[0]),mid=len(rows[1]),shared=len(rows[0]&rows[1]))


def cleaned(arm,folder,seed):
    x=read(arm,folder,seed,large=True,reset_risk=True)
    for key in ("failed","safety","completed"):
        x[key]-=x["unstable"]
    for j,task in enumerate(TASKS):
        with np.load(ROOT/folder/f"{task}_{arm}.npz") as z:
            ev=z["events"]
            assert np.all(ev[ev[:,7]==1,5]==1)
            for g in range(x["completed"].shape[1]):
                block=ev[(ev[:,0]==g)&(ev[:,7]==0)]
                x["distinct_failed_starts"][j,g]=len(np.unique(block[block[:,4]==0,1]))
                x["distinct_completed_starts"][j,g]=len(np.unique(block[:,1]))
    return x


def main():
    counts=audit()
    arms=[[cleaned(arm,*config(i)) for i in range(REPEATS)] for arm in ("plain","we")]
    a,b=[{k:np.concatenate([r[k] for r in v],axis=1) for k in v[0]} for v in arms]
    # Slot weights correct splitting only, so omit nominal-weight interpretations.
    def raw(x):
        return {k:v for k,v in summarize(x).items() if "weight" not in k and not k.startswith("first")}
    diff=contrast(a,b)
    result=dict(reset=raw(a),mid=raw(b),failed_rows=counts,
                paired={k:v for k,v in diff.items() if "weight" not in k},
                repeats=[[raw(r) for r in pair] for pair in zip(*arms)])
    Path("mid_valid.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["reset"],result["mid"],result["paired"])


if __name__=="__main__":
    main()
