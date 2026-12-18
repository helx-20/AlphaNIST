"""Check the stopping bank against every existing reset and audit all its labels."""
import json
from pathlib import Path
import numpy as np
from scripts.build_banks import row_hashes
from frozen_rollout import ROOT,BASE,TASKS,digest,verify


def main():
    verify(BASE)
    manifest={r["idx"]:r for r in json.loads(Path("scale_manifest.json").read_text())}
    assert sorted(manifest)==list(range(660))
    records=[]
    for j,task in enumerate(TASKS):
        seen=set()
        def check(path,n):
            with np.load(path) as b:
                keys=row_hashes(b["states"])
                assert len(keys)==n and not seen.intersection(keys),path
                assert np.array_equal(np.bincount(b["family"]),np.full(5,n//5))
                seen.update(keys)
        for folder,split,n in [("banks","train",320),("banks","eval",160),("extra","train",320)]:
            check(ROOT/folder/f"{task}_{split}.npz",n)
        for idx in range(j,660,20):
            rec=manifest[idx]
            bank=Path("shards/data")/str(idx)/(task+"_"+rec["split"]+".npz")
            assert rec["bank"]==digest(bank)
            check(bank,rec["n"])
        idx=660+j
        folder=Path("shards/data")/str(idx)
        bank=folder/(task+"_valid.npz")
        check(bank,1000)
        path=folder/"steps.npz"
        with np.load(path) as z:
            assert z["model"]==digest(BASE) and z["bank"]==digest(bank)
            assert z["task"]==task and z["seed"]==61000000+idx
            assert z["namespace"]=="scale400_v1_33" and z["split"]=="valid"
            x,e,t,o=(z[k] for k in ("x","episode","tick","out"))
            assert x.dtype==np.float32 and x.shape==(len(e),171) and np.isfinite(x).all()
            assert o.shape==(1000,4) and np.isin(o[:,:3],[0,1]).all() and (o[:,:3].sum(1)==1).all()
            assert (o[:,3]>0).all() and (o[:,3]<=375).all() and np.array_equal(np.bincount(e),o[:,3])
            assert (t>=0).all() and (t<o[e,3]).all()
            assert len(np.unique(e.astype(np.int64)*65536+t))==len(t)==len(e)
            records.append(dict(idx=idx,task=task,steps=len(e),failed=int(1000-o[:,0].sum()),sha256=digest(path)))
    Path("valid_manifest.json").write_text(json.dumps(records,indent=1)+"\n")
    print("VALIDATED",sum(r["steps"] for r in records),sum(r["failed"] for r in records))


if __name__=="__main__":
    main()
