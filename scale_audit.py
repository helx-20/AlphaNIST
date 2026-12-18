"""Validate scale400 shards against all prior training and diagnostic reset banks."""
import json
import sys
from pathlib import Path
import numpy as np
from frozen_rollout import BASE,ROOT,verify,digest,TASKS
from scripts.build_banks import row_hashes


def audit(partial=False,extended=False):
    assert str(ROOT)=="frozen317"
    verify(BASE)
    sha=digest(BASE)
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
        for i in range(67 if extended else 33):
            idx=i*20+j
            split,n={32:("diag",1000),33:("valid",1000),66:("train",640)}.get(i,("train",605))
            d=Path("shards/data")/str(idx)
            bank=d/f"{task}_{split}.npz"
            path=d/"steps.npz"
            if partial and not path.exists():
                continue
            check(bank,n)
            with np.load(path) as z:
                assert z["model"]==sha and z["bank"]==digest(bank)
                assert z["task"]==task and z["split"]==split and z["seed"]==61000000+idx
                assert z["namespace"]==f"scale400_v1_{i}"
                x,e,t,o=(z[k] for k in ("x","episode","tick","out"))
                assert x.dtype==np.float32 and x.shape==(len(e),171) and np.isfinite(x).all()
                assert o.shape==(n,4) and np.isin(o[:,:3],[0,1]).all() and (o[:,:3].sum(1)==1).all()
                assert (o[:,3]<=375).all() and (o[:,3]>0).all() and np.array_equal(np.bincount(e),o[:,3])
                assert (t>=0).all() and (t<o[e,3]).all()
                assert len(np.unique(e.astype(np.int64)*65536+t))==len(t)==len(e)
                records.append(dict(idx=idx,split=split,task=task,n=n,steps=len(e),failed=int(n-o[:,0].sum()),
                                    sha256=digest(path),bank=str(z["bank"])))
    for s in ("train","diag"):
        rows=[r for r in records if r["split"]==s]
        print(s,len(rows),{k:sum(r[k] for r in rows) for k in ("n","steps","failed")})
    if not partial:
        if extended:
            assert len(records)==1340
            prior=json.loads(Path("scale_manifest.json").read_text())+json.loads(Path("valid_manifest.json").read_text())
            by={r["idx"]:r for r in records}
            assert sorted(r["idx"] for r in prior)==list(range(680))
            assert all(by[r["idx"]]["sha256"]==r["sha256"] for r in prior)
            extra=[by[i] for i in range(680,1340)]
            assert sum(r["n"] for r in extra)==400000
            Path("extra_manifest.json").write_text(json.dumps(extra,indent=1)+"\n")
            return
        assert len(records)==660
        Path("scale_manifest.json").write_text(json.dumps(records,indent=1)+"\n")


if __name__=="__main__":
    audit("--partial" in sys.argv,"--extended" in sys.argv)
