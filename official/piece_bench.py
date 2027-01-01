"""Offline diagnostic for integer repeats. Uses all columns, no simulator or actor changes."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
import torch
from piece_budget import counts,energy,exact,even

PARENT='3cacce8ec307045c3f9562a98d67240dbee66bc54d3773d88d2ed829c6c7dc7d'
SOURCE='fd80eb52ae243386d6df9134dcb1dfdac0bf43ba'
ORDER=[f'{name}_{fraction}' for fraction in (0,10,100)
       for name in ('scalar','event','diagonal','imbalance','energy_full','rows_full',
                    'rows_gt1','energy_gt1','failed_gt1','failed_full')]


def terminals(z,n=4096):
    raw=z['lost'].numpy()
    assert raw.ndim==1 and raw.dtype==np.int32
    u=raw.astype(np.int64)//2
    assert ((0<=u)&(u<128*n)).all() and (np.diff(u)>0).all()
    col=u//(32*n)*n+u%n
    c=np.bincount(col,minlength=4*n)
    selected=np.zeros(4*n,dtype=bool)
    selected[z['ids'].numpy()]=True
    assert selected.sum()==n
    assert z['groups'].numpy()[:,1,:].sum(1).tolist()==[int(c[m].sum()) for m in (selected,~selected)]
    return c.reshape(4,n)


def compare(x,y,l,d):
    # One counter per failure at its terminal step. Its sum of squares equals its sum.
    s,e=energy(x,y)
    assert e.sum()>0 and 0<l.sum()<len(l)*32
    a=e/e.sum()
    f=l/l.sum()
    out=[]
    for b in (0.,.1,1.):
        n=counts((1-b)*a+b*f,d)
        adv=exact(s,e,n,d)
        event=exact(l,l,n,d)
        out.extend([adv['scalar']/adv['random'],event['scalar']/event['random'],
                    adv['diagonal'],adv['imbalance']/adv['random'],adv['all_energy'],adv['all_rows'],
                    (n>1).mean(),a[n>1].sum(),f[n>1].sum(),f[n==20].sum()])
    return out


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(4<<20),b''):
            h.update(b)
    return h.hexdigest()


def run(root,tag,method):
    name=tag.capitalize()+'GrowplainS94U4000'
    receipt=Path(name+'.json')
    d=json.loads(receipt.read_bytes())
    assert (d['code'],d['stem'],d['method'],d['parent'])==(SOURCE,name,tag,PARENT)
    assert d['age']==116000 and d['solver_faults']==d['entropy_off']==0 and d['entropy_on']==4000
    assert d['total']['steps']==1048576*4000 and d['total']['selected']==262144*4000
    assert [r['seed'] for r in d['ranks']]==[94,95]
    out=dict(receipt=digest(receipt),files=[],windows={})
    starts=[1000,1936]
    den=[4,8,16]
    values={t:{k:[] for k in den} for t in starts}
    for rank,meta in enumerate(d['ranks']):
        path=root/'target20'/'search'/name/f'groups-{rank}.pt'
        h=meta['hashes'][path.name]
        assert digest(path)==h
        out['files'].append(h)
        book=torch.load(path,weights_only=True,map_location='cpu',mmap=True)
        assert book['rank']==rank and book['method']==method and len(book['rows'])==book['updates']==4000
        assert book['ticks']==128*4000 and [v['step'] for v in book['rows']]==list(range(1,4001))
        for start in starts:
            for z in book['rows'][start:start+64]:
                raw=z['aux'].numpy()
                assert raw.shape==(4*4096,4) and np.isfinite(raw).all()
                w,a,b,mx=raw.astype(float).T
                assert np.all((w>=mx)&(mx>0)&(w<=32.00000001*mx)&(mx<2.79))
                np.testing.assert_allclose(a.sum()/(128*4096),z['avg'],atol=2.e-7,rtol=1.e-6)
                for x,y,l in zip(a.reshape(4,-1),b.reshape(4,-1),terminals(z)):
                    for k in den:
                        values[start][k].append(compare(x,y,l,k))
        del book
    for start in starts:
        label=f'{112001+start}-{112064+start}'
        out['windows'][label]={}
        for k in den:
            z=np.asarray(values[start][k])
            assert z.shape==(512,len(ORDER)) and np.isfinite(z).all()
            out['windows'][label][str(k)]=dict(n=len(z),even=even(k),mean=z.mean(0).tolist(),
                quantile=np.quantile(z,[.05,.5,.95],axis=0).tolist(),better=(z<1).sum(0).tolist())
    return out


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(dict(order=ORDER,results={tag:run(Path(sys.argv[1]),tag,method)
        for tag,method in [('bendw','focus'),('bendr','uniform')]}),allow_nan=False))
