"""CPU replay, warm eligibility, ties, non-contemporaneous births and deliberately broken receipts."""
import numpy as np
import torch
from stream_evidence import inspect,select
from stream_order import Stream,CHECK,CLOCK,FIRST,END,FULL,REF,ROOM,POP,score,arms
from stream_read import POLICY,Journal
from stream_stats import aggregate


def mock(early,variant=False,*,capacity=None,span=144,dense=False,pace=False,drift=None,loan=False):
    rng=np.random.default_rng(696)
    order=rng.permutation(FULL)
    # Stagger the reset streams after the first lifespan.
    first=1+np.arange(FULL)%span
    cycles=END//span+1
    birth=np.r_[np.zeros(FULL,int),np.concatenate([first+span*k for k in range(cycles)])]
    lane=np.tile(np.arange(FULL),1+cycles)
    ix=np.argsort(birth,kind='stable')
    ix=ix[birth[ix]<=END]
    t,lane=birth[ix],lane[ix]
    weights=np.arange(1,7).astype('f')/4
    cdf=np.arange(1,7)/6
    tasks=np.arange(6)%5
    uniform=rng.random(len(t))
    slots=np.searchsorted(cdf,uniform,side='right')
    f=dict(resets=torch.tensor(np.c_[t*FULL+lane,slots]),uniforms=torch.tensor(uniform),
           origin=torch.tensor(weights[slots[:FULL]]),initial_task=torch.tensor(tasks[slots[:FULL]]),
           order=torch.tensor(order),rng=[str(t) for t in range(0,END,32)])
    j=Journal(f,(cdf,weights,tasks))
    ref=j.on_ref
    if loan:
        from loan_order import REFERENCE
        ref=j.pos[j.lane]<REFERENCE
    mask=np.where(ref&j.window)[0][::-1].copy()
    f['reference']=dict(birth=torch.tensor(j.start[mask]),lane=torch.tensor(j.lane[mask]),
                        slot=torch.tensor(j.slot[mask]),steps=torch.tensor(j.end[mask]-j.start[mask]),
                        weight=torch.tensor(j.weight[j.slot[mask]]),values=torch.ones(len(mask),2))
    checks=CHECK
    policy=POLICY
    if drift is not None:
        assert variant and capacity is None and early==8 and not dense and not pace
        from drift_order import DriftOrder,rescore,ACTOR
        policy=ACTOR
        rule=DriftOrder(f['order'],3,1,early)
    elif loan:
        assert variant and capacity is None and early==8 and not dense and not pace
        from loan_order import LoanOrder,CHECK as starts,new_count
        checks=starts
        rule=LoanOrder(f['order'],3,1,early,source='new8')
    elif pace:
        assert variant and capacity is None and early==8 and not dense
        from pace_order import PaceOrder,CHECK as starts,new_count
        checks=starts
        rule=PaceOrder(f['order'],3,1,early,source='new8')
    elif dense:
        assert capacity is None and not variant
        from cadence_order import CadenceOrder,CHECK as dense_checks,budgets
        rule=CadenceOrder(f['order'],3,1,early)
        checks=dense_checks
    elif capacity is not None:
        assert variant
        from capacity_order import CapacityOrder
        rule=CapacityOrder(f['order'],3,1,early,source=capacity)
    elif variant:
        from refit_order import RefitOrder
        rule=RefitOrder(f['order'],3,1,early)
    else:
        rule=Stream(f['order'],3,1,early)
    f['panels']=[]
    steps=[]
    quota=[]
    for t in checks:
        which=j.at(t,np.arange(FULL))
        age=torch.tensor(t-j.start[which])
        w=torch.tensor(weights[j.slot[which]])
        pred=torch.tensor(np.c_[rng.integers(500,3000,FULL),rng.integers(1,40,FULL)],dtype=torch.double)
        if t in (40,392):
            pred.fill_(1.)
        if variant:
            alt=pred.roll(17,0)
            z=torch.stack((score(pred,w)[:,1],score(alt,w)[:,1]),dim=1)
            pred=torch.stack((pred,alt),dim=1)
            if drift is not None:
                z=rescore(pred,w,z,rates=drift)
        else:
            z=score(pred,w)
        offset=rule.cursor
        p=rule.choose(t,age,z)
        row=dict(t=t,random=str(t),pred=pred,scores=z,src=p.source,ages=p.ages,
                 use=p.membership,dst=p.destination,taken=p.taken,k=p.k,fresh=p.fresh)
        if variant:
            row.update(rule.diag)
        if dense:
            row.update(score_ms=1.,limits=budgets(t,p.fresh))
        f['panels'].append(row)
        if t>=FIRST:
            ids=np.stack((p.source,p.destination),1)
            steps.append(j.end[which[ids]]-t)
            size=(len(ids),2,8)
            row.update(offset=offset,dist=[torch.zeros(size),torch.ones(size)],actions=torch.zeros(size),error=0.)
            quota.append(p.taken)
    f['steps']=torch.tensor(np.concatenate(steps))
    f['gain']=torch.tensor(rng.random((len(f['steps']),2)))
    if variant or dense:
        f['parts']=torch.stack((f['gain'],torch.zeros_like(f['gain'])),2)
    r=dict(index=3,rank=1,early=early,arms=rule.methods,policy=policy,proof=[],
           births=int((j.window&j.on_pool).sum()),refs=len(mask),union=rule.finish(),counts=np.sum(quota,0).tolist())
    if loan:
        r['backward']='highest'
    if pace or loan:
        r['focus']=new_count(f)
    return r,f,j


def test():
    torch.set_num_threads(2)
    for early in (0,8,16,24):
        r,f,j=mock(early)
        q=inspect(r,f,j,early,None,False)
        assert len(q['id'])==r['union'] and 0<q['quota']<128
        assert len(np.unique(q['id']))<len(q['id'])
        assert 0<q['denominator']<POP
        assert aggregate([q],early)['openings']==q['denominator']
        assert q['age'].min()>=min(32,early if early else 32)
        if early:
            assert q['age'].min()<32
        if early==0:
            assert q['use'][:,3].sum()<q['quota']
        row=f['panels'][-1]
        for data,key in ((f,'steps'),(row,'ages'),(row,'src'),(row,'dst'),
                         (f['reference'],'birth'),(f['reference'],'steps')):
            a=data[key]
            data[key]=a+1
            try:
                inspect(r,f,j,early,None,False)
            except AssertionError:
                pass
            else:
                raise AssertionError('undetected corruption '+key)
            data[key]=a
        # Resetting the warm-up histories for the final allocation is not allowed.
        which=j.at(352,j.pool)
        age=352-j.start[which]
        panel=f['panels'][-8]
        forget=select(352,age,np.ones((POP,4),bool),panel['scores'].numpy()[j.pool],panel['k'],18,early)
        assert not np.array_equal(j.pool[forget.any(1)],panel['src'].numpy())


if __name__=='__main__':
    test()
    print('Independent ordered decisions, full tapes, warm-up, four modes and corruption checks passed')
