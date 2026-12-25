"""Reconstruct the immutable candidate table and conditional opening IDs before matching."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from stream_read import inputs,locate,unit,sha,POLICY,FITTED,LAW
from stream_order import FIRST,CLOCK,CHECK,POP,FULL
from refit_check import Replay
from refit_report import MODEL,CODE,CENTER,FORMAL,NAMES
from fork_timing import Panel,Learner,study,pick


def replay(f,j,learn):
    # Each arm sees the same lane scores, but has its own prior nominations.
    methods=Replay()
    pool=j.pool
    assert len(pool)==POP and np.all(np.diff(pool)>0)
    history=np.full((POP,4),-1,np.int64)
    lower=np.array([32,8,32,8])
    windows=[[] for _ in NAMES]
    observed=[[] for _ in NAMES]
    mask=previous=None
    count=0
    for t,z in zip(CHECK,f['panels'],strict=True):
        assert t==z['t']
        idx=j.at(t,pool)
        birth=j.start[idx]
        ids=birth*FULL+pool
        age=t-birth
        assert age.min()>=0 and age.max()<350
        w=j.weight[j.slot[idx]].astype(float)
        assert (w>0.).all() and (w<2.097).all()
        _,_,full,_=methods.forecast(z,pool,age,w,None,False)
        s=full[pool]
        n=int((age==0).sum())
        cap=min(16,n//2)
        assert z['fresh']==n and z['k']==cap
        fresh=history!=ids[:,None]
        eligible=(age[:,None]>=lower)&(age[:,None]<=128)
        if t==FIRST:
            mask=history.copy()
        winners=methods.choose(z,age,fresh,s,cap)
        loc=np.flatnonzero(winners.any(1))
        np.testing.assert_array_equal(z['src'],pool[loc])
        np.testing.assert_array_equal(z['use'],winners[loc])
        np.testing.assert_array_equal(z['ages'],age[loc])
        assert winners.sum(0).tolist()==z['taken']
        if learn is not None and t>=160:
            current=[Panel(ids,age,s[:,a//2],fresh[:,a]&eligible[:,a],cap) for a in range(4)]
            if previous is not None:
                for a,book in enumerate(learn):
                    book.add(previous[a],current[a])
                count+=1
            previous=current
        if t in CLOCK:
            window=(mask!=ids[:,None])&eligible
            assert not (winners&~window).any()
            for a in range(4):
                windows[a].append(Panel(ids,age,s[:,a//2],window[:,a],cap))
                observed[a].append(np.flatnonzero(winners[:,a]))
        history=np.where(winners,ids[:,None],history)
    assert count==(31 if learn is not None else 0)
    for arm,real in zip(windows,observed):
        assert len(arm)==len(CLOCK)==8
        for x,y in zip(pick(arm),real,strict=True):
            np.testing.assert_array_equal(np.sort(x),y)
    return windows


def authenticated(jobs,work,mode,base):
    path=work/('trial76'+mode+'.json')
    data=json.loads(path.read_bytes())
    assert data['mode']==mode and data['version']==CODE and data['decision']==MODEL
    assert (data['policy'],data['head'],data['table'],data['center']['sha'])==(POLICY,FITTED,LAW,CENTER)
    assert tuple(data['arms'])==NAMES and data['times']==list(CLOCK) and data['checks']==len(CHECK)
    assert data['trial']==(None if mode=='pilot' else sha(work/'trial76pilot.json'))
    recs=iter(data['records'])
    material,seen,law=base
    sources=[('Pilot',13910)] if mode=='pilot' else FORMAL
    n=4 if mode=='pilot' else 96
    assert data['count']==len(sources)*n and len(data['records'])==2*data['count']
    for label,first in sources:
        folder,cards=locate(jobs,'Judge',label,n,'fz23',CODE)
        for i in range(first,first+n):
            for rank in (0,1):
                r,f,j,m=unit(folder,i,rank,'judge',law,material,seen,cards)
                source=next(recs)
                assert all(m[k]==source[k] for k in m)
                assert r['center']==CENTER and r['decision']==MODEL and r['counts']==source['counts']
                yield f,j,source
    assert next(recs,None) is None


def fit(jobs,work,base):
    learners=[Learner() for _ in NAMES]
    for f,j,rec in authenticated(jobs,work,'pilot',base):
        replay(f,j,learners)
    return learners


def table(learners,work):
    entries={}
    for name,learner in zip(NAMES,learners,strict=True):
        entries[name]=dict(n=learner.count.tolist(),positive=learner.positive.tolist(),
                           total=learner.mass.tolist(),delay=learner.estimate().tolist())
    return dict(pilot=sha(work/'trial76pilot.json'),rules=entries,clocks=[160,400,8],strength=64)


def run(jobs,root,work,mode):
    base=inputs(root,work)[:3]
    assert mode in ('pilot','formal')
    learners=fit(jobs,work,base)
    frozen=table(learners,work)
    if mode=='pilot':
        return frozen
    path=work/'timing76pilot.json'
    assert json.loads(path.read_bytes())==frozen
    delays=[learner.estimate() for learner in learners]
    data=[]
    for f,j,rec in authenticated(jobs,work,mode,base):
        windows=replay(f,j,None)
        result=[study(xs,d) for xs,d in zip(windows,delays,strict=True)]
        assert [r['used'] for r in result]==rec['counts']
        assert all(r['cap']==rec['quota'] for r in result)
        data.append(dict(index=rec['index'],rank=rec['rank'],arms=result))
    totals={}
    for a,name in enumerate(NAMES):
        rows=[item['arms'][a] for item in data]
        totals[name]={key:sum(r[key] for r in rows) for key in rows[0]}
        t=totals[name]
        assert np.isclose(t['online']-t['g'],t['early']+t['last'],rtol=1.e-9,atol=1.e-5)
    assert len(data)==576
    return dict(pilot=sha(path),trial=sha(work/'trial76formal.json'),version=CODE,decision=MODEL,
                times=list(CLOCK),arms=NAMES,units=len(data),totals=totals,blocks=data)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path,sys.argv[1:-1]),sys.argv[-1]),indent=1,allow_nan=False))
