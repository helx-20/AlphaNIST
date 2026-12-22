"""Describe endpoint differences by the starting policy's outcomes on other seeds."""
import json
import sys
from pathlib import Path

import numpy as np

from replication_cells import run as cells
from search_outcomes import read
from state_risk import digest

GROUPS=('no_other_seed','all_other_clean','other_failure')


def label(slots,base):
    """One bank and task. Exclude every same-seed draw, even repeated lanes."""
    assert slots.ndim==2 and slots.shape==base.shape and slots.shape[0]>1
    assert slots.dtype.kind in 'iu' and slots.min()>=0
    assert base.dtype==np.bool_
    _,inv=np.unique(slots.ravel(),return_inverse=True)
    ids=inv.reshape(slots.shape)
    ng=ids.max()+1
    keys=ids+ng*np.arange(len(slots))[:,None]
    def others(w):
        total=np.bincount(inv,w.ravel(),minlength=ng)
        same=np.bincount(keys.ravel(),w.ravel(),minlength=ng*len(slots))
        return (total[ids]-same[keys]).astype(int)
    n=others(np.ones_like(slots))
    failed=others(~base)
    assert ((failed>=0)&(failed<=n)).all()
    return np.where(n==0,0,1+(failed>0)),n


def summarize(mask,c,m):
    assert mask.shape==c.shape[:-1] and c.shape==m.shape and m.shape[-1]==2
    assert c.dtype==m.dtype==mask.dtype==np.bool_
    a,b=c[mask],m[mask]
    return dict(per_pair=int(mask.sum()),control=(~a).sum(0).tolist(),
                method=(~b).sum(0).tolist(),won=(~a&b).sum(0).tolist(),
                lost=(a&~b).sum(0).tolist(),net=(b.sum(0)-a.sum(0)).tolist())


def contributions(slots,types,c,m,reps=5000):
    """Bootstrap whole slots, retaining all their outcomes and varying seed labels."""
    assert slots.shape==types.shape==c.shape[:-1] and reps%100==0 and reps>=100
    assert slots.ndim==3 and np.isin(types,range(len(GROUPS))).all()
    gain=(m.astype(float)-c).mean(-1)
    est=np.bincount(types.ravel(),gain.ravel(),minlength=len(GROUPS))*100/slots.size
    out=np.zeros((reps,len(GROUPS)))
    rng=np.random.default_rng(7341)
    for index,y,labels in zip(slots,gain,types,strict=True):
        for ids,delta,kind in zip(index,y,labels,strict=True):
            distinct,inv=np.unique(ids,return_inverse=True)
            n=np.bincount(inv)
            sums=np.stack([np.bincount(inv,delta*(kind==g)) for g in range(len(GROUPS))],1)
            for i in range(0,reps,100):
                j=rng.integers(0,len(distinct),size=(100,len(distinct)))
                out[i:i+100]+=sums[j].sum(1)/n[j].sum(1)[:,None]
    out*=100/(slots.shape[0]*slots.shape[1])
    band=float(np.percentile(np.max(abs(out-est),axis=1),95))
    def report(point,v):
        return dict(pp=float(point),interval=np.percentile(v,[2.5,97.5]).tolist())
    return dict(full=report(est.sum(),out.sum(1)),radius=band,
                groups=[dict(**report(x,out[:,i]),band=[x-band,x+band]) for i,x in enumerate(est)])


def run(root,source):
    d=json.loads(source.read_text())
    ref=cells(root,source)
    assert ref==json.loads(source.with_name(source.stem+'Cells.json').read_text())
    records=d['evaluations']
    bases={r['models']['start']['sha'] for r in records}
    assert len(bases)==1
    blocks=[]
    for report in records:
        path=root/'search45'/('wave'+str(d['plan']['wave']))/str(report['seed'])
        ys={}
        for k in ('start','c1','m1','c2','m2'):
            y,_,idx=read(path,k,report,k)
            if not ys:
                ids=idx
            np.testing.assert_array_equal(ids,idx)
            ys[k]=y==0
        assert ids.shape==(5,4096)
        rows=[label(s.reshape(8,512),y.reshape(8,512))
              for s,y in zip(ids,ys['start'],strict=True)]
        cats,counts=[np.stack(v).reshape(ids.shape) for v in zip(*rows,strict=True)]
        c,m=[np.stack([ys[k+'1'],ys[k+'2']],-1) for k in ('c','m')]
        blocks.append((ids,cats,counts,c,m))
    slots,types,n,c,m=[np.stack(v) for v in zip(*blocks,strict=True)]
    assert slots.shape==(4,5,4096)
    full=summarize(n>=0,c,m)
    assert full['net']==ref['all']['net'] and full['won']==ref['all']['wins']
    assert full['lost']==ref['all']['losses']
    tab=contributions(slots,types,c,m)
    for k,v in tab['full'].items():
        np.testing.assert_allclose(v,d['result']['contrasts']['pooled']['macro'][k],atol=1e-12,rtol=0)
    groups=[]
    for j,name in enumerate(GROUPS):
        mask=types==j
        main=summarize(mask,c,m)
        strata={str(i):summarize(mask&(n==i),c,m) for i in np.unique(n[mask])}
        tasks=[summarize(mask[:,i],c[:,i],m[:,i]) for i in range(5)]
        banks=[summarize(b,u,v) for b,u,v in zip(mask,c,m,strict=True)]
        for key,x in main.items():
            for items in (strata.values(),tasks,banks):
                np.testing.assert_array_equal(x,np.sum([v[key] for v in items],axis=0))
        groups.append(dict(name=name,all=main,by_other_draws=strata,by_task=tasks,by_bank=banks,
                           contribution=tab['groups'][j]))
    for key,x in full.items():
        np.testing.assert_array_equal(x,np.sum([v['all'][key] for v in groups],axis=0))
    return dict(method=d['plan']['method'],source=digest(source),base=bases.pop(),
                task_names=d['tasks'],full=full,contrast=tab['full'],radius=tab['radius'],groups=groups)


if __name__=='__main__':
    assert len(sys.argv)>2 and len(set(sys.argv[2:]))==len(sys.argv)-2
    data={k:run(Path(sys.argv[1]),Path(k+'.json')) for k in sys.argv[2:]}
    assert len({row['base'] for row in data.values()})==1
    print(json.dumps(data,indent=2,allow_nan=False))
