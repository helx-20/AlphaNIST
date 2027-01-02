"""Lock thresholds using only W113 development scores and paired development trials."""
import json
from pathlib import Path
import sys
import numpy as np

from bridge_rules import DEV,STAGE,ORIGINAL,RISK,RATES,source,write,digest
from bridge_read import load_verified


def levels(x):
    assert x.ndim==1 and x.dtype==np.float32 and np.isfinite(x).all()
    vals=np.quantile(x,1.-np.array(RATES),method='higher')
    assert 0<=min(vals)<max(vals)<1 and np.all(np.diff(vals)<0)
    return dict(observations=len(x),rates=list(RATES),levels=vals.tolist(),
                realized=[float((x>k).mean()) for k in vals])


def grid(root,cards):
    assert len(cards)==len(DEV)
    base=[load_verified(root,'base','old',seed,card) for seed,card in zip(DEV,cards)]
    d=dict(dev=list(DEV),old=ORIGINAL,risk=RISK,cards=list(cards),
           results=[r for r,_ in base],**levels(np.concatenate([t['scores'] for _,t in base])))
    sha=write(root/STAGE/'grid.json',d)
    print('GRID',sha,d['levels'],d['observations'])


def paired(base,other):
    a,x=base
    b,y=other
    assert a['initial']==b['initial']
    assert all(a['spec'][k]==b['spec'][k] for k in ('card','seed','bank','source','implementation','old','risk','factor'))
    assert np.array_equal(x['slots'],y['slots'])
    s,t=x['y']==0,y['y']==0
    assert s.shape==t.shape==(20480,)
    return [int((t&~s).sum()),int((s&~t).sum())]


def choose(rows):
    # Tie break by smaller realized new action share, then higher threshold.
    assert len(rows)==len(RATES)+2
    def key(j):
        x=rows[j]
        return x['success'],-x['new']/x['actions'],x['level']
    return max(range(len(RATES)),key=key),max(range(len(rows)),key=key)


def lock(root,name,cards):
    assert len(cards)==len(DEV)
    marks=source(root,name)
    path=root/STAGE/'grid.json'
    g=json.loads(path.read_bytes())
    assert g['dev']==list(DEV)
    base=[load_verified(root,'base','old',seed,card) for seed,card in zip(DEV,cards)]
    rows=[]
    for code,level in zip([f'p{i}' for i in range(len(RATES))]+['new','old'],g['levels']+[-1.,1.]):
        other=base if code=='old' else [load_verified(root,name,code,seed,card) for seed,card in zip(DEV,cards)]
        saved,lost=np.sum([paired(a,b) for a,b in zip(base,other)],axis=0).tolist()
        success=sum(b[0]['counts'][0] for b in other)
        assert success-sum(b[0]['counts'][0] for b in base)==saved-lost
        assert all(b[0]['spec']['level']==level for b in other)
        rows.append(dict(code=code,level=level,success=success,saved=saved,lost=lost,
                         new=sum(b[0]['new'] for b in other),actions=sum(b[0]['actions'] for b in other),
                         results=[r for r,_ in other]))
    j,k=choose(rows)
    d=dict(dev=list(DEV),model=marks,cards=list(cards),grid=digest(path),rows=rows,
           winner=j,level=rows[j]['level'],including_endpoints=rows[k]['code'])
    sha=write(root/STAGE/('lock-'+name+'.json'),d)
    print('LOCK',name,sha,j,d['level'],d['including_endpoints'],[r['success'] for r in rows])


if __name__=='__main__':
    root=Path(sys.argv[1])
    if sys.argv[2]=='grid':
        grid(root,sys.argv[3:])
    else:
        lock(root,sys.argv[2],sys.argv[3:])
