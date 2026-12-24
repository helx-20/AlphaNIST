"""Allocate frozen variance changes to selected tasks by the exact midpoint product rule."""
from pathlib import Path
import json,sys
import numpy as np
from cycle_analysis import HEAD,HEAD_KEYS,REPS,SEED,estimate
from cycle_report import check
from cycle_rule import POP
from fork_head_report import PREFIX,CODE,read,sha

SOURCE='92106e930595e37be272a44ba4641b034da984e1934691cb51c0a77019846d45'
LABELS=(*HEAD,'common','head_only','duration_only')


def groups(a,u):
    assert a.shape==(len(u),8) and u.shape==(len(a),4)
    h,d=u[:,1].astype(bool),u[:,3].astype(bool)
    mask=np.column_stack([u,h&d,h&~d,d&~h])
    z=np.column_stack([np.ones(len(a)),a[:,4:6].mean(1),a[:,6]])
    parts=np.stack([mask[a[:,2]==j].T@z[a[:,2]==j] for j in range(5)],1)
    np.testing.assert_allclose(parts[1],parts[4]+parts[5],rtol=1e-11,atol=1e-7)
    np.testing.assert_allclose(parts[3],parts[4]+parts[6],rtol=1e-11,atol=1e-7)
    np.testing.assert_allclose(parts[1]-parts[3],parts[5]-parts[6],rtol=1e-11,atol=1e-7)
    return parts


def split(x):
    assert x.shape[-1]==42 and np.isfinite(x).all()
    c,v=x[...,0,None,None],x[...,1,None,None]
    assert (c>0).all() and (v>0).all()
    d,g=np.moveaxis(x[...,2:].reshape(x.shape[:-1]+(4,5,2)),-1,0)
    assert (d>=0).all()
    def both(q):
        left=np.concatenate([q,q[...,[1,1,1],:]],axis=-2)
        right=np.concatenate([np.zeros_like(q),q[...,[0,2,3],:]],axis=-2)
        return left-right,(left+right).sum(-1,keepdims=True)/2
    dd,md=both(d)
    dg,mg=both(g)
    cost=dd*(v-mg)/(c*v)
    save=dg*(c+md)/(c*v)
    y=np.concatenate([x[...,:2],d.sum(-1),g.sum(-1)],axis=-1)
    base,change=estimate(y,head=True)
    np.testing.assert_allclose((cost-save).sum(-1),change/base[...,None],atol=1e-13,rtol=1e-11)
    return cost,save


def stats(x,proof):
    assert x.shape==(4,16,42)
    cost,save=split(x.mean((0,1)))
    point=cost-save
    rng=np.random.default_rng(SEED)
    ix=rng.integers(0,16,size=(REPS,4,16))
    rep=[]
    for idx in np.array_split(ix,50):
        a,b=split(x[np.arange(4)[None,:,None],idx].mean((1,2)))
        rep.append(a-b)
    bs=np.vstack(rep)
    sd=bs.std(axis=0,ddof=1)
    assert sd.min()>0
    k=np.percentile((np.abs(bs-point)/sd).max((1,2)),95)
    lo,hi=np.percentile(bs,[2.5,97.5],axis=0)
    out={}
    for i,name in enumerate(HEAD_KEYS):
        ref=proof[name]
        np.testing.assert_allclose(point[i].sum(),ref['net'],atol=1e-13,rtol=0)
        np.testing.assert_allclose(np.percentile(bs[:,i].sum(1),[2.5,97.5]),ref['single'],atol=1e-13,rtol=0)
        out[name]=[dict(net=p,charge=d,saving=g,single=[l,r],joint=[p-k*s,p+k*s])
                   for p,d,g,l,r,s in zip(point[i],cost[i],save[i],lo[i],hi[i],sd[i],strict=True)]
    return dict(critical=k,count=point.size,seed=SEED,reps=REPS,parts=out)


def run(jobs,source):
    assert sha(source)==SOURCE
    old=json.loads(source.read_text())
    assert old['source']==CODE and not old['pilot']
    proof=iter(old['raw'])
    rows=[]
    totals=np.zeros((len(LABELS),5,3))
    for i in range(4000,4064):
        folder=jobs/('FzJudge'+('First' if i<4032 else 'Second')+'fz10')
        assert sha(folder/'freeze.sha')==CODE
        for j in (0,1):
            z,h=read(folder/PREFIX,i,j,'judge')
            p=next(proof)
            assert (i,j,h,z['random'])==(p['index'],p['rank'],p['sha'],p['random'])
            vals,a,u=check(z)
            block=groups(a,u)
            totals+=block
            dg=block[:4,:,1:]/POP
            np.testing.assert_allclose(dg.sum(1).T.ravel(),vals[2:],atol=1e-10)
            rows.append(np.r_[vals[:2],dg.ravel()])
    assert next(proof,None) is None
    detail=old['desc']['all']
    assert totals[4,:,0].sum()==detail['overlap'][1][3]
    for j,m in enumerate(HEAD):
        v=detail['groups'][m]['by_task']
        np.testing.assert_allclose(totals[j],[[r[t] for t in ('n','d','g')] for r in v],atol=1e-7,rtol=1e-11)
    x=np.asarray(rows).reshape(16,4,2,42).mean(2).transpose(1,0,2)
    return dict(source=SOURCE,reference=x.mean((0,1))[:2].tolist(),
                counts={m:[dict(n=int(n),steps=d,gain=g) for n,d,g in a] for m,a in zip(LABELS,totals,strict=True)},
                **stats(x,old['statistics']['comparisons']['all']))


if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),allow_nan=False,indent=2))
