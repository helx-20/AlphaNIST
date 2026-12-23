"""One common, training-only reset table shared by both devices and both arms."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from five_banks import BANKS
from fixed_five import TASKS
from search_trial import START,SAFETY
from state_risk import digest,load
from target_training import fingerprint


SIZE=262144
WIDTH=4096
SEEDS=(66,67)
SOURCES=tuple(range(70,102))
IDENTITY='798cb2a77da87f916d73d635f7af3481a1d6b2be70040b176c015f2fe4d33465'
MATERIAL=('670d4cdd6d984b2dd6b9b3d7f90653fb32277d2bb965ca404cfd21c22b0cfe63',
          '90d9ddd8c4ade718432ce57e7e9ff4ec86f948b6929ec5ae6652b23cbabdd572')
REFERENCE='230fee1ad8efe25aafde77d7bcb50c07a7315bf86fe306480ab128cb5082b2f6'
TRAINS=('3898ceadff2e55ba7d32b44d90c32febad250ebd69f18f3412e0c146afb41c04',
        '5c2b2b84c6133d691d65fba4630c163b63f81db923b62879032561cce01d78cc')
COUNTS=[51798,50026,52096,54388,53836]
ORDER=620331


def location(root):
    return root/'target20'/'pool62'


def identities(bank):
    x=bank['state']
    c=bank['cells']
    assert c.dtype==torch.long and x.dtype==torch.float32 and x.shape==(len(c),72)
    assert torch.isfinite(x).all() and c.min()>=0 and c.max()<35
    return {(int(k)%5,v.tobytes()) for k,v in zip(c.tolist(),(x+0.).numpy(),strict=True)}


def score_table(cells,risk):
    """Identical risk always gives identical proposal, regardless of task."""
    assert cells.dtype==torch.long and cells.ndim==1 and (cells>=0).all() and (cells<35).all()
    assert risk.shape==cells.shape and risk.dtype==torch.float64
    assert torch.isfinite(risk).all() and risk.min()>=0 and risk.max()<=1 and risk.sum()>0
    t=cells%5
    n=torch.bincount(t,minlength=5)
    assert (n>0).all()
    p=.2/n[t].double()
    q=.5/len(t)+.5*risk/risk.sum()
    assert float(q.min())>=.5/len(t)
    for a in (p,q):
        assert abs(float(a.sum())-1)<1.e-12
    np.testing.assert_allclose(np.bincount(t,weights=(q*(p/q))),.2,rtol=0,atol=1.e-12)
    return p,q


def historical(root):
    """Check ranking on other training tables, never adjusting scores by task."""
    paths=[]
    for method,sha in zip(('Ordinary','Bandtotal'),TRAINS,strict=True):
        stem=f'Search{method}S66U1000'
        p=Path(stem+'.json')
        assert digest(p)==sha
        rec=json.loads(p.read_bytes())
        assert rec['solver_faults']==0 and rec['start']==START
        paths.append((root/'target20'/'search'/stem,rec))
    parts=[]
    for rank,seed in enumerate(SEEDS):
        items=[]
        for folder,rec in paths:
            f=folder/f'control-{seed}.pt'
            assert digest(f)==rec['ranks'][rank]['record']
            a=load(f)
            assert a['seed']==seed and a['bank']==MATERIAL[rank]
            items.append(a)
        plain,band=items
        assert torch.equal(plain['slots']['cells'],band['slots']['cells'])
        data=band['draw_summary']['band_info']
        assert data['model']==SAFETY and data['bank']==MATERIAL[rank]
        r=data['probabilities'].double()
        assert r.shape==(8192,3) and r.min()>=0
        assert plain['slots']['fields'][:4]==['steps','completed','failed','safety']
        c=plain['slots']['counts']
        assert not c[[0,2]].any()
        parts.append((plain['slots']['cells']%5,r[:,1:].sum(1),c[1]))
    tasks,pred,counts=[torch.cat(x) for x in zip(*parts,strict=True)]
    result=[]
    for j in range(5):
        ix=tasks==j
        x=pred[ix]
        v=counts[ix]
        top=v[x.argsort(descending=True,stable=True)[:len(v)//10]]
        def item(tab):
            return dict(completed=int(tab[:,1].sum()),failures=int(tab[:,2].sum()),
                        rate=float(tab[:,2].sum().double()/tab[:,1].sum()))
        rate=item(v)
        result.append(dict(slots=len(x),predicted=float(x.mean()),observed=rate,top_decile=item(top),
                           multiple=float(x.mean()/rate['rate'])))
    return dict(training=list(TRAINS),by_task=result)


def build(root):
    base=root/'target20'
    pool=[]
    logs=[]
    for s in SOURCES:
        p=base/'search'/f'SearchOrdinaryS{s//2*2}U1000'/f'catalog-{s}.pt'
        a=load(p)
        assert a['seed']==s and list(a['info']['tasks'])==list(TASKS)
        if pool:
            assert a['info']==pool[0]['info']
        assert a['state'].shape==(8192,72) and a['cells'].shape==(8192,)
        pool.append({k:a[k] for k in ('info','state','cells')})
        logs.append(digest(p))
    assert hashlib.sha256(''.join(logs).encode()).hexdigest()==IDENTITY
    order=torch.randperm(SIZE,generator=torch.Generator().manual_seed(ORDER))
    b={k:torch.cat([p[k] for p in pool])[order].contiguous() for k in ('state','cells')}
    b['info']=pool[0]['info']
    assert torch.bincount(b['cells']%5).tolist()==COUNTS
    ids=identities(b)
    assert len(ids)==SIZE
    materials=[]
    for s,sha in zip(SEEDS,MATERIAL,strict=True):
        p=base/'runA'/f'catalog-{s}.pt'
        assert digest(p)==sha
        data=load(p)
        assert data['seed']==s and data['info']==b['info'] and ids.isdisjoint(identities(data))
        assert fingerprint([data['mu'],data['friction']])==data['material']
        materials.append({k:data[k] for k in ('seed','mu','friction','material')})
    b['materials']=materials
    assert all(torch.equal(materials[0][k],materials[1][k]) for k in ('mu','friction'))
    ref=root/'rollouts'/'StableScale20.pt'
    assert digest(ref)==REFERENCE and digest(ref.with_name('StableEqual20.pt'))==SAFETY
    d=load(ref)['summary']
    assert d['sha']==START
    labels=['StableScale20-'+s for s in ('train','valid','diag')]+d['extra_train']
    checks=[(root/'rollouts'/k/'bank.pt',sha) for k,sha in zip(labels,d['banks'],strict=True)]
    checks.extend((root/'fiveBanks'/str(s)/'bank.pt',sha) for s,sha in BANKS.items())
    assert len(checks)==27
    for path,sha in checks:
        assert digest(path)==sha
        z=load(path)
        assert z['info']==b['info'] and ids.isdisjoint(identities(z))
    b['report']=dict(sources=list(SOURCES),digest=IDENTITY,parts=logs,permute=ORDER,size=SIZE,
                     unique=len(ids),counts=COUNTS,tasks=list(TASKS),
                     states=fingerprint([b['state'],b['cells']]),materials=list(MATERIAL),
                     excluded_banks=[s for _,s in checks],overlap=0,reference=REFERENCE,classifier=SAFETY)
    return b


def check(root,sha):
    p=location(root)/'shared.pt'
    assert len(sha)==64 and digest(p)==sha
    d=load(p)
    v=d['report']
    assert v['digest']==IDENTITY and v['tasks']==list(TASKS) and v['unique']==v['size']==SIZE
    assert d['state'].shape==(SIZE,72) and d['cells'].shape==(SIZE,)
    assert torch.bincount(d['cells']%5).tolist()==v['counts']==COUNTS
    assert v['states']==fingerprint([d['state'],d['cells']])
    return d


def run(root,create):
    fresh=build(root)
    path=location(root)/'shared.pt'
    if create:
        path.parent.mkdir(exist_ok=False)
        with path.open('xb') as f:
            torch.save(fresh,f)
    sha=digest(path)
    saved=check(root,sha)
    assert saved['report']==fresh['report'] and saved['info']==fresh['info']
    for a,b in zip(saved['materials'],fresh['materials'],strict=True):
        assert a['seed']==b['seed'] and fingerprint([a['mu'],a['friction']])==b['material']==a['material']
    return dict(file=sha,**saved['report'],calibration=historical(root))


if __name__=='__main__':
    torch.set_num_threads(2)
    assert len(sys.argv)==3 and sys.argv[2] in ('create','check')
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]=='create'),allow_nan=False,indent=2))
