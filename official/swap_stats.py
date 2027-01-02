"""Attribute the mean and noise contributions in both replacement orders on identical test slots."""
import json,sys
from pathlib import Path
import numpy as np
from bridge_rules import TEST,digest,STAGE,ORIGINAL,RISK,source
from bridge_gate import paired
from bridge_note import check
from bridge_read import load_verified
from bridge_stats import groups,draw_by_task,intervals,diff,summary
import swap_read
from swap_router import align,ARMS,CODES,CARDS,PARENT


SEED=144319


def variants(part):
    assert part in ('114','120','all','114o','114z','114d','120o','120d')
    return tuple(v+str(a) for a in (114,120) for v in ARMS
                 if not (v.endswith('z') and a==120) and
                 (part=='all' or (part[:3]==str(a) and (len(part)==3 or
                     v in ARMS[:3] and part[3]=='o' or v[-1]==part[3]))))


def verified(root,folder,names):
    assert names and len(names)==len(set(names))
    old=[load_verified(root,'base','old',seed,card) for seed,card in zip(TEST,CARDS,strict=True)]
    assert all(o[0]['spec']['implementation']==PARENT for o in old)
    slots=groups(np.stack([o[1]['slots'] for o in old]))
    assert sum(len(np.unique(x)) for x in slots)==37530
    before=groups(np.stack([o[1]['y'] for o in old]))
    files={}
    outcomes={}
    for name in names:
        f=folder/f'bridge{name}.json'
        d=json.loads(f.read_bytes())
        check(d,name[:4],int(name[4:]))
        assert d['old']==ORIGINAL and d['model']==source(root,name)['sha'] and d['risk']==RISK
        assert d['lock']==digest(root/STAGE/f'lock-{name}.json')
        assert d['grid']==digest(root/STAGE/'grid.json')
        assert d['records']['test']['old']==[o[0] for o in old]
        rec={c:[] for c in CODES}
        rows={c:[] for c in (*CODES,'new')}
        for o,seed,card,h in zip(old,TEST,CARDS,d['records']['test']['new'],strict=True):
            new=load_verified(root,name,'new',seed,card)
            paired(o,new)
            assert new[0]==h
            rows['new'].append(new[1]['y'])
            for c in CODES:
                swap=swap_read.load_verified(root,name,c,seed,card)
                align(new,swap,c)
                rec[c].append(swap[0])
                rows[c].append(swap[1]['y'])
        outcomes[name]={c:groups(np.stack(y)) for c,y in rows.items()}
        assert diff(before,outcomes[name]['new'])==d['test']['paired']['new_old']
        files[name]=dict(sha=digest(f),swap=rec)
    return files,slots,before,outcomes


def expand(m,s,t):
    # m: mean moved first. s: scale moved first. t: both moved.
    return dict(total=t,mean_first=m,scale_first=s,mean_last=t-s,scale_last=t-m,
                interaction=t-m-s,mean_avg=(m+t-s)*.5,scale_avg=(s+t-m)*.5)


def analyze(slots,before,outcomes,reps=5000):
    assert slots.shape==before.shape==(5,5,4096)
    assert set(outcomes).issubset(variants('all')) and outcomes
    vectors=[]
    meta={}
    for name,r in outcomes.items():
        assert set(r)=={'new','mean','scale'}
        q={}
        for c in ('mean','scale','new'):
            y=r[c]
            assert y.shape==before.shape and np.isin(y,(0,1,2)).all()
            g=(y==0).astype('i1')-(before==0).astype('i1')
            vectors.append(g)
            q[c]=dict(summary=summary(y),old=diff(before,y))
            assert q[c]['old']['net']==int(g.sum())
        q['mean_last']=diff(r['scale'],r['new'])
        q['scale_last']=diff(r['mean'],r['new'])
        meta[name]=q
    arr=np.stack(vectors,-1)
    obs=arr.sum((0,1,2))/1024
    samples=draw_by_task(arr,slots,reps,SEED).mean(0)
    points,draws={},{}
    for j,(name,r) in enumerate(meta.items()):
        span=slice(3*j,3*j+3)
        x=expand(*obs[span])
        y=expand(*samples[:,span].T)
        for term in x:
            k=name+'_'+term
            points[k]=float(x[term])
            draws[k]=y[term]
        assert r['mean_last']['net']==x['mean_last']*1024
        assert r['scale_last']['net']==x['scale_last']*1024
        assert x['mean_avg']+x['scale_avg']==x['total']
        np.testing.assert_allclose(y['mean_avg']+y['scale_avg'],y['total'],rtol=0,atol=1.e-12)
    assert len(points)==8*len(outcomes)
    return dict(rows=meta,old=summary(before),stats=intervals(points,draws,tuple(points)),seed=SEED,draws=reps)


if __name__=='__main__':
    names=variants(sys.argv[3])
    files,s,b,r=verified(Path(sys.argv[1]),Path(sys.argv[2]),names)
    print(json.dumps(dict(files=files,**analyze(s,b,r)),sort_keys=True,allow_nan=False))
