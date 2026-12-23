"""Check common draws, matched material, chronology and distinct openings on fresh seed pairs."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from five_banks import OFFICIAL
from pool_catalog import WIDTH,SIZE
from pool_publish import REFERENCE,BANK
from replica_choice import check,CONTROL,ORDER,SMOKE,SEED_PAIRS
from state_risk import digest,load
from target_training import fingerprint


def read(root,report,rank):
    r=report['ranks'][rank]
    s=r['seed']
    path=root/'target20'/'search'/report['stem']/f"{report['arm']}-{s}.pt"
    assert digest(path)==r['record']
    rec=load(path)
    a=rec['draw_summary']
    assert rec['seed']==s and a['seed']==s+760000
    assert rec['ticks']==a['tick']==report['updates']*32 and rec['bank']==report['reference']['bank']
    assert rec['material']==r['material'] and rec['initial']==r['initial']
    assert fingerprint([rec['first']])==r['batch0']
    u=a['uniforms']
    assert u.dtype==torch.float64 and u.shape==(a['total'],) and a['total']==r['total_draws']
    assert fingerprint([u[:WIDTH]])==r['stream']
    assert torch.all((u>=0)&(u<1))
    resets=a['resets'].numpy()
    at,ix=resets.astype(np.int64).T
    assert np.array_equal(resets,np.column_stack((at,ix)))
    assert len(at)==len(u) and np.array_equal(np.sort(at[:WIDTH]),np.arange(WIDTH))
    assert at[WIDTH]>=WIDTH and (np.diff(at//WIDTH)>=0).all()
    assert np.array_equal(rec['first'].numpy()[at[:WIDTH]],ix[:WIDTH])
    edges=a.get('after',[])
    offsets=np.searchsorted(at//WIDTH,edges,side='right').tolist()
    assert offsets==a.get('reset_offset',[])
    assert offsets==r.get('versions',[])
    p,q=rec['p'],rec['q']
    assert fingerprint([p,q])==report['reference']['table']
    tables=a['versions'].numpy() if 'versions' in a else q.numpy()[None]
    assert np.array_equal(tables[0],q.numpy()) and tables.shape==(len(edges)+1,SIZE)
    assert np.all(tables>=.5/SIZE) and np.allclose(tables.sum(1),1.,rtol=0,atol=1.e-10)
    for table,lo,hi in zip(tables,[0,*offsets],[*offsets,len(u)],strict=True):
        cdf=table.cumsum()
        cdf[-1]=1.
        assert np.array_equal(np.searchsorted(cdf,u[lo:hi].numpy(),side='right'),ix[lo:hi])
    return dict(p=p,q=q,u=u,slot=ix,initial=r['initial'],material=r['material'],seed=s)


def compare(plain,fresh):
    assert plain['seed']==fresh['seed'] and fresh['material']==plain['material']
    assert torch.equal(plain['p'],fresh['p'])
    assert (plain['q']==1./SIZE).all() and not torch.equal(plain['q'],fresh['q'])
    assert plain['initial']!=fresh['initial']
    n=min(len(plain['u']),len(fresh['u']))
    assert n>=WIDTH and torch.equal(plain['u'][:n],fresh['u'][:n])
    same=plain['slot'][:n]==fresh['slot'][:n]
    assert same.shape==(n,) and not same[:WIDTH].all()
    return dict(seed=plain['seed'],common=n,stream=fingerprint([plain['u'][:n]]),
                material=fresh['material'],same_index=int(same.sum()),same_first=int(same[:WIDTH].sum()))


def paired(root,folder,m,s,n):
    assert m in ORDER and n in (36,5000)
    records={}
    src={}
    for method in (CONTROL,m):
        name=f'Search{method.capitalize()}S{s}U{n}'
        path=folder/(name+'.json')
        d=json.loads(path.read_bytes())
        assert d['log']==digest(folder/(name+'.log'))
        assert d['stem']==name and d['start']==OFFICIAL and not d['solver_faults']
        assert d['total']['steps']==n*32*WIDTH*2 and d['updates']==n
        assert [r['seed'] for r in d['ranks']]==[s,s+1]
        src[method]=digest(path)
        records[method]=d
    a,b=records.values()
    assert a['initial_lr']==b['initial_lr'] and a['entropy']==b['entropy']==.006
    assert a['model']['sha']!=b['model']['sha'] and a['arm']=='control'
    for k in ('open','closed','change_before'):
        assert a['schedule'][k]==b['schedule'][k]
    assert a['schedule']['open']==(24 if n==36 else 4000)
    for k in ('bank','model','sha','inputs','size','mean_score'):
        assert a['reference'][k]==b['reference'][k]
    assert a['reference']['bank']==BANK and a['reference']['sha']==REFERENCE and a['reference']['size']==SIZE
    assert a['reference']['table']!=b['reference']['table']
    ranks=[compare(read(root,a,j),read(root,b,j)) for j in (0,1)]
    assert ranks[0]['stream']!=ranks[1]['stream']
    return dict(parent=OFFICIAL,method=m,control=CONTROL,first=s,updates=n,sources=src,
                models={k:v['model']['sha'] for k,v in records.items()},ranks=ranks,
                reference=REFERENCE,bank=a['reference']['bank'],steps=a['total']['steps'],
                totals={k:v['total'] for k,v in records.items()})


def run(root,first):
    choice=Path('replicaChoice63.json')
    m=check(json.loads(choice.read_bytes()))
    assert first in (SMOKE,*sum(SEED_PAIRS,()))
    result=paired(root,Path('.'),m,first,36 if first==SMOKE else 5000)
    return dict(**result,choice=digest(choice))


if __name__=='__main__':
    torch.set_num_threads(2)
    assert len(sys.argv)==3
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),allow_nan=False,indent=2))
