"""Read the paired per-update logs. Decompose observed changes by update position, not by cause."""
from pathlib import Path
import numpy as np
import json, hashlib, sys

CUTS=((0,1),(1,5),(5,10),(10,15),(15,20))
LABELS=('第 1 次','第 2–5 次','第 6–10 次','第 11–15 次','第 16–20 次')


def scale(sd):
    x=np.asarray(sd,dtype=np.float32)
    assert x.shape==(8,) and np.isfinite(x).all()
    return (x.clip(1.e-6,1.e6)*np.float32(.4)).astype(np.float64)


def periods(length):
    assert length in (1000,7000)
    return [(0,1000)]+([(1000,6000),(6000,7000)] if length==7000 else [])


def measure(a,b,beta,path):
    n=len(a)
    assert a.shape==b.shape==(n,20,7,8) and a.dtype==b.dtype==np.float64
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and np.array_equal(a[:,:,4:],b[:,:,4:])
    assert np.array_equal(path[:-1],a[::200,0,5]) and path.shape==(n//200+1,8)
    assert np.isfinite(path).all() and (path>0).all() and (a[:,:,5]>0).all()
    assert np.all((a[:,:,6]==1)|(a[:,:,6]==0))
    before=a[:,:,5,3]
    after=np.concatenate([before.ravel()[1:],path[-1:,3]]).reshape(n,20)
    delta=np.log(after)-np.log(before)
    assert np.allclose(delta.reshape(-1,4000).sum(1),np.diff(np.log(path[:,3])),atol=1.e-12,rtol=0)
    z=(a[:,:,:4,3]+b[:,:,:4,3])*.5
    net=z[:,:,2]-beta*z[:,:,3]
    def pack(i,j,l,r):
        g=net[i:j,l:r]
        d=delta[i:j,l:r]
        return dict(count=g.size,grad=z[i:j,l:r].sum((0,1)).tolist(),log_change=float(d.sum()),
                    log_abs=float(np.abs(d).sum()),rising=int((d>0).sum()),
                    falling=int((d<0).sum()),against=int((d*g>0).sum()),zero=int((d*g==0).sum()),
                    active=int(a[i:j,l:r,6,3].sum()))
    return [dict(begin=i,end=j,parts=[pack(i,j,l,r) for l,r in CUTS]) for i,j in periods(n)]


def read(root,tag,hashes,beta,path):
    import torch
    assert beta in (0,.0024)
    assert tag.startswith('CleanRowsf') and tag.endswith('GrowplainS96U'+str((len(path)-1)*200))
    rows=[]
    for seed,h in zip([96,97],hashes,strict=True):
        f=root/tag/f'global-{seed}.pt'
        with f.open('rb') as file:
            assert hashlib.sha256(file.read()).hexdigest()==h
            file.seek(0)
            doc=torch.load(file,map_location='cpu',weights_only=False)
        assert doc['coef']==beta
        rows.append(doc['balance'].numpy())
    return dict(run=tag,coef=beta,hashes=hashes,periods=measure(*rows,beta,path))


if __name__=='__main__':
    root,tag,hashes,coef,sd=sys.argv[1:]
    path=np.stack([scale(row) for row in json.loads(sd)])
    print(json.dumps(read(Path(root),tag,hashes.split(','),float(coef),path),allow_nan=False))
