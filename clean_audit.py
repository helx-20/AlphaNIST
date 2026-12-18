"""Audit cleaned rerolls against prior reset keys, never infer validity from time."""
import json
from pathlib import Path
import numpy as np
from clean_collect import source
from frozen_rollout import BASE,ROOT,TASKS,digest,verify
from scripts.build_banks import row_hashes


def main():
    verify(BASE)
    model=digest(BASE)
    rows=[]
    for j,task in enumerate(TASKS):
        with np.load(ROOT/"banks"/f"{task}_eval.npz") as z:
            seen=row_hashes(z["states"])
        for idx in range(j,1380,20):
            bank,seed,split,_,_=source(idx)
            path=Path("shards/clean")/f"{idx}.npz"
            with np.load(path) as z, np.load(bank) as b:
                assert z["seed"]==seed and z["task"]==task and z["split"]==split
                assert z["model"]==model and z["bank"]==digest(bank)
                keys=row_hashes(b["states"])
                assert len(keys)==len(b["states"]) and not seen.intersection(keys)
                seen.update(keys)
                ids,e,t,o,x=(z[k] for k in ("original","episode","tick","out","x"))
                n=len(ids)
                assert np.all(np.diff(ids)>0) and ids[0]>=0 and ids[-1]<len(keys)
                assert len(keys)==n+int(z["dropped"])
                assert o.shape==(n,4) and np.isin(o[:,:3],[0,1]).all() and (o[:,:3].sum(1)==1).all()
                assert ((o[:,3]>=1)&(o[:,3]<=375)).all()
                assert np.array_equal(np.bincount(e),o[:,3]) and (t>=0).all() and (t<o[e,3]).all()
                assert len(np.unique(e.astype(np.int64)*65536+t))==len(t)==len(e)
                assert np.array_equal(e[t==0],np.arange(n))
                assert x.shape==(len(e),171) and x.dtype==np.float32 and np.isfinite(x).all()
                rows.append(dict(idx=idx,task=task,split=split,n=n,dropped=int(z["dropped"]),
                                 drift=int(z["drift"]),steps=len(e),failed=int(n-o[:,0].sum()),
                                 bank=digest(bank),sha256=digest(path)))
    rows.sort(key=lambda r:r["idx"])
    for split,expected in [('train',800000),('valid',20000),('diag',20000)]:
        group=[r for r in rows if r["split"]==split]
        assert sum(r['n']+r['dropped'] for r in group)==expected
        print(split,{k:sum(r[k] for r in group) for k in ('n','dropped','drift','steps','failed')})
    Path('clean_manifest.json').write_text(json.dumps(rows,indent=1)+'\n')


if __name__=='__main__':
    main()
