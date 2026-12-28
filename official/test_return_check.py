"""Coordinate two independently implemented histories with perturbations."""
import numpy as np
import torch
from return_index import Index
from return_check import Check


def run():
    seed=80
    width=73
    k=15
    tasks=np.arange(k)%5
    n=560
    rng=np.random.default_rng(52)
    ix=Index(width,k,'cpu',seed)
    slot=torch.arange(width)%k
    age=torch.zeros(width,dtype=torch.long)
    at=[np.arange(width)]
    slots=[slot.numpy().copy()]
    record=[]
    for t in range(n):
        done=rng.random(width)<.134
        lane=np.flatnonzero(done)
        rng.shuffle(lane)
        sel=rng.integers(k,size=len(lane))
        fresh=ix.pick(torch.from_numpy(sel))
        risk=torch.from_numpy(done&(rng.random(width)<.57))
        record.append((slot.numpy().copy(),age.numpy().copy(),np.flatnonzero(risk)))
        ix.put(t,slot,age,risk)
        at.append(width*(1+t)+lane)
        slots.append(sel)
        slot[lane]=torch.from_numpy(sel)
        ix.offset[lane]=fresh
        age+=1
        age[lane]=0
    loc=np.cumsum([0]+[len(row) for row in at])
    a=np.concatenate(at)
    s=np.concatenate(slots)
    proof=dict(rows=torch.cat(ix.log),max_error=torch.zeros(72),width=2878)
    def check():
        o=Check(proof,seed,width,tasks,a,s)
        o.ticks=n
        for t,(sl,age0,b) in enumerate(record):
            ix=slice(*loc[t:t+2])
            o.before(t,ix,a[ix]%width,sl,age0)
            o.close(t,slice(*loc[t+1:t+3]),sl,age0,b,np.ones_like(b,dtype=bool))
        return o
    o=check()
    proof.update(entered=o.used,count=o.used+o.unmatured,back_to_regular=o.cross,offset_sum=o.shift)
    report=o.report()
    assert report['played']>400 and np.all(np.array(report['short_seen'])==3)
    assert report['events']>report['slots_written']>300
    pos=next(i for i,v in enumerate(proof['rows']) if v[1])
    for field in (0,1):
        proof['rows'][pos,field]+=1
        try:
            check()
        except AssertionError:
            pass
        else:
            raise ValueError('changed replay path')
        proof['rows'][pos,field]-=1
    # Pure timeout must use the original deadline, including the retained clock.
    o.offset[0]=339
    ix=slice(0,0)
    sl=np.arange(width)%k
    for age0,valid in [(9,False),(10,True),(349,False)]:
        bad=np.array([0])
        try:
            o.close(10,ix,sl,np.full(width,age0),bad,np.zeros(1,dtype=bool))
        except AssertionError:
            if valid:
                raise
        else:
            assert valid
    print('RETURN_REPLAY_OK',report['played'],o.cross)


if __name__=='__main__':
    run()
