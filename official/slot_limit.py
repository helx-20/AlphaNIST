"""Finite-sample floors for a positive start-slot multiplier, with fixed observed paths."""
from itertools import combinations
from pathlib import Path
import sys,io,json
import numpy as np
from slot_limit_read import load,HASHES,CACHE,COLS,SIZE,FIRST

LABELS=('raw','adam')
PIN='9c1818e71ec85e29246777942e23dc5b66bf885a38348a03e64d5066c03aa001'


def metric(rows,q,axis,full=False):
    assert axis in (0,1) and rows.ndim==3 and rows.shape[1:]==(len(q),6)
    a=rows[:,:,1]
    b=rows[:,:,2+axis]
    c=a.sum(0)
    v=b.sum(0)
    n=rows[:,:,0].sum(0)
    mass=np.sqrt(c*v)
    single=n==1
    active=n>0
    before=np.sqrt(a*b).sum(0)
    total=c.sum()*v.sum()
    uniform=(c/q).sum()*(q*v).sum()
    assert (q>0).all() and total>0 and uniform>0
    best=mass.sum()**2
    sep=before.sum()**2
    foresight=rows[:,:,4+axis].sum()**2
    assert 0<foresight<=sep*(1+1.e-12) and sep<=best*(1+1.e-12)
    assert best<=min(total,uniform)*(1+1.e-12)
    o=dict(episodes=int(n.sum()),slots=int(active.sum()),ratio=best/total,uniform=best/uniform,
           by_file=sep/total,by_path=foresight/total,root=mass.sum()/n.sum())
    if full:
        assert ((a==0)==(b==0)).all() and (a>=0).all() and (b>=0).all()
        ratio=np.sqrt(np.divide(b,a,where=a>0,out=np.zeros_like(a)))
        num=sum(a[i]*a[j]*(ratio[i]-ratio[j])**2 for i,j in combinations(range(len(a)),2))
        gap=np.divide(num,mass+before,where=active,out=np.zeros_like(c))
        np.testing.assert_allclose(gap,mass-before,rtol=2e-10,atol=1e-12*mass.max())
        np.testing.assert_allclose(mass[single],rows[:,single,4+axis].sum(0),rtol=1.e-12)
        weight=np.sqrt(v[active]/c[active])
        weight/=np.dot(q[active],weight)
        np.testing.assert_allclose((weight*c[active]).sum()*(v[active]/weight).sum(),best,rtol=1.e-11)
        o.update(steps=int(c.sum()),value=v.sum(),one=int(single.sum()),one_cost=c[single].sum()/c.sum(),
                 one_value=v[single].sum()/v.sum(),distinct_sources=int(((a>0).sum(0)>1).sum()),
                 root_gap=gap.sum(),root_mass=mass.sum(),source_peak=before.sum(),current=total,uniform_cost=uniform)
    return o


def describe(x,q,axis):
    m=metric(x,q,axis,True)
    m['first3']=metric(x[:3],q,axis)
    # The last file uses half the number of reference lanes. Keep it outside comparable subsets.
    groups={}
    for r in range(1,7):
        items=[metric(x[list(idx)],q,axis) for idx in combinations(range(6),r)]
        z=np.array([d['ratio'] for d in items])
        groups[str(r)]=dict(subsets=len(items),min=z.min(),avg=z.mean(),max=z.max(),
                            root=np.mean([d['root'] for d in items]))
    m['subsets']=groups
    m['without']=[metric(np.delete(x,i,axis=0),q,axis)['ratio'] for i in range(len(x))]
    return m


def run(folder):
    data=np.load(io.BytesIO(load(folder/'slotLimit95.npz',PIN)),allow_pickle=False)
    y,q=data['stats'],data['q']
    assert data['names'].tolist()==list(HASHES) and tuple(data['columns'])==COLS
    assert y.shape==(7,SIZE,6) and q.shape==(SIZE,)
    assert np.isfinite(y).all() and (y>=0).all() and ((y[:,:,:1]==0)==(y==0)).all()
    assert (y[:,:,:2]==np.floor(y[:,:,:2])).all() and np.isfinite(q).all()
    np.testing.assert_allclose(q.sum(),1.,atol=1e-11,rtol=0)
    ids=json.loads(str(data['ids']))
    meta=[dict(source=f,first=k,episodes=int(r[:,0].sum()),slots=int((r[:,0]>0).sum()),steps=int(r[:,1].sum()))
          for f,k,r in zip(HASHES,FIRST,y,strict=True)]
    return dict(inputs=HASHES,data=PIN,first3=CACHE,ids=ids,files=meta,
                metric={k:describe(y,q,i) for i,k in enumerate(LABELS)})


if __name__=='__main__':
    assert len(sys.argv)==2
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
