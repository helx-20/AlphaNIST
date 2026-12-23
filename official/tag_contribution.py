"""Post-hoc decompositions of completed replications on disjoint tables."""
from pathlib import Path
import json
import sys

import numpy as np

from replication_cells import run as records
from search_outcomes import read
from start_groups import TAGS,TASKS
from state_risk import digest,load


def resample(difference,slots,tags,reps=5000,*,by_cell=False):
    """Targets are additive percentage points of the full macro, keeping each denominator."""
    assert difference.shape==(*slots.shape,2) and slots.shape==tags.shape
    assert slots.ndim==3 and slots.dtype.kind in 'iu' and slots.min()>=0
    assert tags.dtype.kind in 'iu' and (tags>=0).all() and (tags<len(TAGS)).all()
    assert np.isin(difference,[-1,0,1]).all() and reps%100==0 and reps>=100
    if by_cell:
        assert slots.shape[1]==len(TASKS)
        tags=tags.astype(int)*len(TASKS)+np.arange(len(TASKS))[None,:,None]
    groups=len(TAGS)*(len(TASKS) if by_cell else 1)
    rng=np.random.default_rng(7341)
    weights=difference.mean(-1)
    est=np.bincount(tags.ravel(),weights.ravel(),minlength=groups)*100./slots.size
    at=np.zeros((reps,groups))
    for rows,bank,labels in zip(weights,slots,tags,strict=True):
        for y,index,label in zip(rows,bank,labels,strict=True):
            distinct,inv=np.unique(index,return_inverse=True)
            n=np.bincount(inv)
            sums=np.bincount(inv,y)
            kind=np.zeros(len(n),int)
            kind[inv]=label
            assert np.array_equal(kind[inv],label)
            for i in range(0,reps,100):
                pick=rng.integers(0,len(distinct),size=(100,len(distinct)))
                scale=n[pick].sum(1)
                key=kind[pick]+groups*np.arange(100)[:,None]
                add=np.bincount(key.ravel(),sums[pick].ravel(),minlength=100*groups)
                at[i:i+100]+=add.reshape(100,-1)/scale[:,None]
    at*=100./(slots.shape[0]*slots.shape[1])
    deviations=abs(at-est).max(1)
    joint=float(np.percentile(deviations,95))
    joint99=float(np.percentile(deviations,99))
    def describe(point,samples):
        return dict(pp=float(point),interval=np.percentile(samples,[2.5,97.5]).tolist())
    if by_cell:
        # Profile every cell, including the categories with no net changes.
        both=float(np.percentile(deviations,97.5))
        rows=[]
        for i,point in enumerate(est):
            j,k=divmod(i,len(TASKS))
            hit=tags==i
            rows.append(dict(key=i,tag=TAGS[j],task=TASKS[k],
                             trials=int(2*hit.sum()),net=difference[hit].sum(0).tolist(),
                             contribution=describe(point,at[:,i]),
                             band=[point-joint,point+joint],band975=[point-both,point+both]))
        return dict(full=describe(est.sum(),at.sum(1)),radius=joint,radius975=both,rows=rows)
    out=[]
    for i,point in enumerate(est):
        other=est.sum()-point
        m=tags==i
        out.append(dict(tag=TAGS[i],trials=int(2*m.sum()),net=difference[m].sum(0).tolist(),
                        contribution=describe(point,at[:,i]),band=[point-joint,point+joint],
                        band99=[point-joint99,point+joint99],
                        rest=describe(other,at.sum(1)-at[:,i])))
    return dict(full=describe(est.sum(),at.sum(1)),radius=joint,radius99=joint99,by_type=out)


def run(root,key,*,by_cell=False):
    source=Path(key+'.json')
    raw=Path(key+'Cells.json')
    d=json.loads(source.read_text())
    checks=records(root,source)
    assert checks==json.loads(raw.read_text()) and checks['source']==digest(source)
    folder=root/'search45'/f"wave{d['plan']['wave']}"
    blocks=[]
    for report in d['evaluations']:
        path=folder/str(report['seed'])
        labels=load(path/'bank.pt')['cells'].long().numpy()
        ys={}
        for k in ('c1','m1','c2','m2'):
            outcome,_,idx=read(path,k,report,k)
            if not ys:
                ids=idx
            np.testing.assert_array_equal(ids,idx)
            ys[k]=(outcome==0).astype(np.int8)
        delta=np.stack([ys['m1']-ys['c1'],ys['m2']-ys['c2']],axis=-1)
        blocks.append((delta,ids,labels[ids]//5))
    diff,slots,tags=(np.stack(rows,axis=0) for rows in zip(*blocks,strict=True))
    assert slots.shape==(4,len(TASKS),4096)
    tab=resample(diff,slots,tags,by_cell=by_cell)
    for j,item in enumerate(tab['rows' if by_cell else 'by_type']):
        cells=[checks['cells'][j]] if by_cell else checks['cells'][5*j:5*j+5]
        assert sum(c['trials']*2 for c in cells)==item['trials']
        np.testing.assert_array_equal(item['net'],np.sum([c['net'] for c in cells],axis=0))
    for k,v in tab['full'].items():
        np.testing.assert_allclose(v,d['result']['contrasts']['pooled']['macro'][k],atol=1e-12,rtol=0)
    return dict(method=d['plan']['method'],source=digest(source),cells=digest(raw),**tab)


if __name__=='__main__':
    assert len(sys.argv)>2 and len(set(sys.argv[2:]))==len(sys.argv)-2
    out={name:run(Path(sys.argv[1]),name) for name in sys.argv[2:]}
    print(json.dumps(out,indent=2,allow_nan=False))
