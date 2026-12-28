"""Rarefaction of observed failures at equal per-slot counts. No resimulation."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
from dense_exposure import checked,digest,earlier,ARMS,WIDTH,BANK,PARENT,SLOTS


def chance(n,f,k):
    assert n.shape==f.shape==k.shape and n.ndim==1
    assert all(x.dtype==np.int64 for x in (n,f,k))
    assert (k>=0).all() and (k<=n).all() and (f>=0).all() and (f<=n).all()
    out=np.zeros(n.shape,np.float64)
    out[k>n-f]=1.
    take=np.minimum(f,k)
    avoid=np.maximum(f,k)
    idx=np.flatnonzero((take>0)&(k<=n-f))
    # C(n-f,k) / C(n,k) = C(n-k,f) / C(n,f). Use the shorter product.
    if len(idx):
        ii=np.repeat(idx,take[idx])
        j=np.arange(len(ii))-np.repeat(np.cumsum(take[idx])-take[idx],take[idx])
        l=np.bincount(ii,weights=np.log1p(-avoid[ii]/(n[ii]-j)),minlength=len(n))
        out[idx]=-np.expm1(l[idx])
    assert (out>=0).all() and (out<=1).all()
    assert not out[(k==0)|(f==0)].any()
    assert (out[(k==n)&(f>0)]==1).all()
    return out


def verified(root,name,receipt,totals,cells):
    fn=Path(name+'.json')
    assert digest(fn)==receipt['sha']
    b=json.loads(fn.read_bytes())
    assert b['age']==88000 and b['parent']==PARENT and b['bank']==BANK and b['model']['sha']==receipt['actor']
    y=np.zeros((SLOTS,2),np.int64)
    for row,seed in zip(b['ranks'],[80,81],strict=True):
        d=checked(root/name/f'control-{seed}.pt',row['record'])
        a=d['slots']
        assert row['seed']==seed==d['seed'] and d['ticks']==128000
        assert list(a['fields'])[1:3]==['completed','failed'] and np.array_equal(a['cells'].numpy(),cells)
        assert not a['counts'][[0,2]].any()
        y+=a['counts'][1,:,1:3].numpy()
    n,f=y.T
    assert n.sum()==totals['completed'] and f.sum()==totals['total']
    assert (n>0).sum()==totals['completed_distinct'] and (f>0).sum()==totals['distinct']
    return n,f


def report(left,right,h,t):
    a,b=left
    c,d=right
    k=np.minimum(a,c)
    p=chance(a,b,k)
    q=chance(c,d,k)
    def one(ix):
        n=int((b[ix]>0).sum())
        m=int((d[ix]>0).sum())
        y=float(p[ix].sum())
        z=float(q[ix].sum())
        assert y<=n and z<=m
        return dict(slots=int(ix.sum()),overlap=int((k[ix]>0).sum()),common=int(k[ix].sum()),
                    completions=[int(a[ix].sum()),int(c[ix].sum())],observed=[n,m],matched=[y,z],
                    delta=n-m,matched_delta=y-z,difference_from_sampling=(n-y)-(m-z))
    r=one(h>=0)
    for key,parts in [('history',[one(h==i) for i in range(3)]),
                      ('task',[one(t==j) for j in range(5)]),
                      ('mixed_task',[one((h==1)&(t==j)) for j in range(5)])]:
        correct=r if key!='mixed_task' else r['history'][1]
        for x in ['slots','common','overlap','delta','matched_delta','difference_from_sampling']:
            np.testing.assert_allclose(sum(u[x] for u in parts),correct[x],atol=1e-8)
        r[key]=parts
    return r


def run(path):
    filename=Path('exposure97base4000.json')
    assert digest(filename)=='cc75e0d44ed33cd3a737f601fe5b8bc24d5b2111c56d95144c6d08734e7a0895'
    x=json.loads(filename.read_bytes())
    assert x['parent']==PARENT and x['bank']==BANK
    root=path/'target20/search'
    cells,h=earlier(root)
    data={k:verified(root,ARMS[tag]+'GrowplainS80U4000',a['source'],a,cells)
          for tag,a in x['arms'].items() for k in [dict(plain='P',mildbag='M',deepbag='D')[tag]]}
    assert set(data)==set('PMD')
    out={k:report(data[k[0]],data[k[1]],h,cells%5) for k in ('MP','DP','DM')}
    assert out['DP']['delta']==-24545 and [q['delta'] for q in out['DP']['history']]==[-16042,-8503,0]
    return dict(exposure=digest(filename),history=['success_only','mixed','failure_only'],pairs=out)


if __name__=='__main__':
    torch.set_num_threads(2)
    f=run(Path(sys.argv[1]))
    with open(sys.argv[2],'x') as w:
        json.dump(f,w,allow_nan=False,indent=2,sort_keys=True)
        w.write('\n')
    for k,r in f['pairs'].items():
        for a in [r,*r['history']]:
            print(k,a['delta'],round(a['matched_delta'],3),round(a['difference_from_sampling'],3))
