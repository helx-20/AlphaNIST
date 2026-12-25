"""Check shared-source bookkeeping against fresh Python sets and independent tie sorting."""
import torch
import numpy as np
from sequence_schedule import Admission,REF,FULL,POP,ROOM,CAPS,TIMES,phases,early_choice


def test_choice():
    def pick(x):
        base=dict(seed=768182,primary=[8,16,24],reps=10000,critical=2.)
        def summary(h):
            return dict(raw={'ratio':dict(defined=True,invalid=0,se=.5,value=h-1.,joint=[h-2.,h])})
        base['estimates']={str(t):summary(v) for t,v in zip(base['primary'],x)}
        base['approved']=[t for t,v in zip(base['primary'],x) if v<0]
        return early_choice(base)
    assert pick([0.,1.,0.])==0
    assert pick([-1.,-1.,-.5])==8
    assert pick([0.,-.5,-1.])==24
    assert pick([1.,-.2,.1])==16


def check(early,n,pattern):
    order=torch.randperm(FULL)
    q=Admission(order,early)
    candidates=order[REF+ROOM:].tolist()
    assert len(candidates)==POP==3392
    alive=torch.ones(FULL,dtype=torch.bool)
    sets=[set() for _ in q.plans]
    dest=set()
    count={}
    for t in phases(early):
        if pattern==2:
            n=min(n,4000//t)
        alive[order[REF+ROOM+n:]]=False
        score=(torch.randint(0,7,(FULL,)).double() if pattern else torch.ones(FULL,dtype=torch.double))
        x=q.choose(t,alive,score)
        values=score.tolist()
        ranked=sorted(candidates[:n],key=lambda i:-values[i])
        caps=[0,0,24] if t<32 else [a[TIMES.index(t)] for a in CAPS[:len(sets)]]
        ids=set()
        for arm,(prior,k) in enumerate(zip(sets,caps,strict=True)):
            pool=[j for j in ranked if j not in prior]
            chose=pool[:k]
            assert x.available[arm]==len(pool)
            assert x.selected[arm]==len(chose)
            assert chose==x.source[x.use[:,arm]].tolist()
            prior.update(chose)
            ids.update(chose)
        assert [j for j in ranked if j in ids]==x.source.tolist()
        assert not dest.intersection(x.destination.tolist())
        dest.update(x.destination.tolist())
        assert dest==set(order[REF:REF+len(dest)].tolist())
        for lane in ids:
            count[lane]=count.get(lane,0)+1
    assert q.finish()==[len(x) for x in sets]
    if n==POP:
        assert min(q.finish())==192
        if pattern==0:
            assert max(count.values())>=2 and len(dest)>192


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.manual_seed(1000)
    test_choice()
    for e in (0,8,16,24):
        for n in (0,1,47,48,49,96,192,POP):
            for mode in range(3):
                check(e,n,mode)
    print('Gate, ties, shrinkage, shared/delayed sources, receipts and distinct destinations OK')
