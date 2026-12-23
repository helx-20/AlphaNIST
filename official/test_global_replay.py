"""Exercise a 64-step mixed-task rollout and challenge the reconstructed origin and weights."""
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile

import torch

from global_replay import replay
from light_split import transfer
from pool_catalog import SIZE,WIDTH
from pool_draw import PoolStarts
from pool_runtime import PoolTarget
from pool_split import plan,Tickets
from risk_coverage import Coverage
from risk_draw import indices
from state_risk import load
from tree_slots import SlotAudit


def sample(tree):
    torch.manual_seed(7)
    ticks=64
    dev='cpu'
    n=WIDTH
    cells=torch.arange(SIZE)%35
    risk=(torch.arange(SIZE)%97).double()/96
    slots=torch.full((n,),-1,dtype=torch.long)
    sampler=NS(_scores=[],_group_size=SIZE,state_ids=NS(torch=slots),indices=NS(torch=slots.int()),
               invalid_requests=NS(torch=torch.zeros(n,dtype=torch.bool)))
    def reset(*,env_ids,state_ids):
        slots[env_ids]=state_ids[env_ids]
        sampler.indices.torch[env_ids]=slots[env_ids].int()
        return sampler.state_ids
    sampler.reset=reset
    a=NS(_sampler=sampler,sampled_slots=slots)
    target=PoolTarget.__new__(PoolTarget)
    target.acc=a
    target.trace=torch.empty((ticks,6),dtype=torch.float64)
    target.lanes=torch.arange(1,n+1)
    target.draw=draw=PoolStarts(cells,760066,risk)
    draw.install(a)
    lanes=torch.arange(n)
    sampler.reset(env_ids=lanes)
    first=slots.clone()
    twelfths=torch.tensor([3,6,12,16])
    count=torch.zeros(5,6,dtype=torch.long)
    bucket=torch.zeros(20,4,dtype=torch.long)
    levels=torch.ones(n)
    last=torch.zeros_like(slots)
    records=Tickets()
    coin=torch.Generator().manual_seed(820066)
    age=last.clone()
    stats=SlotAudit(cells,list(range(7)))
    rows=[]
    lows=[]
    sizes=[]
    drops=[]
    masses=[]
    failed=[]
    st=NS(num_envs=n,num_transitions_per_env=32,device=dev)
    with tempfile.TemporaryDirectory() as tmp:
        ledger=Coverage(st,Path(tmp)/'bill.pt',True)
        for t in range(ticks):
            if tree and t and not t%8:
                task=cells[slots]%5
                scores=torch.rand(n,dtype=torch.float64).round(decimals=3)
                p=plan(task,age,levels,scores,coin)
                records.record(t,scores,p)
                idx=p.src
                typ=task[idx]
                col=(torch.full_like(idx,t),typ,age[idx],slots[idx],p.fan,levels[idx]*12,scores[idx],p.fan-1)
                rows.append(torch.stack(col,1).float())
                sizes.append(p.sizes)
                drops.append(p.drop)
                count[:,0]+=torch.tensor(p.sizes)
                count[:,1:].index_add_(0,typ,torch.stack((torch.ones_like(idx),p.fan==4,levels[idx]<1,
                                                           p.fan-1,(p.fan-1)*int(t%32!=0)),1).long())
                low=scores[torch.cat([p.dst[:,None],p.keep],1)]
                lows.append(torch.stack((low,low,low),2).float())
                s=idx[p.owner]
                for x in (slots,age,sampler.indices.torch):
                    x[p.dst]=x[s]
                ledger.copy(s,p.dst)
                transfer(levels,last,p)
            w=levels*draw.ratio[slots]
            target.before(t,slots,levels,w,ledger.root,age)
            done=(lanes+t)%19==0
            bad=done&(lanes%4==0)
            stats.add(slots,cells[slots]%5,levels,age,done,bad,bad,bad)
            key=(levels[:,None]*12).round().eq(twelfths).long().argmax(1)*5+cells[slots]%5
            bucket.index_add_(0,key,torch.stack((torch.ones_like(done),done,bad,bad),1).long())
            ledger.record(t+1,slots,done,bad)
            masses.append(w)
            failed.append(bad)
            if t%32==31:
                v=torch.stack(masses)
                ledger.consume(torch.stack(failed),v,indices(v,coin),v.flatten().double()*(v.numel()/v.double().sum()))
                masses,failed=[],[]
            age+=1
            sampler.reset(env_ids=lanes[done].flip(0))
            age[done]=0
            levels[done]=1.
        ledger.save(ticks)
        bill=load(ledger.path)
    d=dict(draw_summary=draw.audit(),slots=stats.data(),ticks=ticks,seed=66,bank='synthetic',first=first,
           draws=draw.counts,mode='tree' if tree else 'control',p=draw.p,q=draw.q)
    tape=dict(seed=66,bank=d['bank'],trace=target.trace)
    forks=None
    if tree:
        tape.update(records.data(ticks))
        forks=dict(rows=torch.cat(rows),counts=count,per_check=torch.tensor(sizes),bucket=bucket.view(4,5,4),
                   temporal={'low':torch.cat(lows)},slot_totals=d['slots'],period=8,quota=50,
                   dropped=torch.bincount(torch.cat(drops),minlength=4))
    args=(d,tape,bill,forks,risk.numpy())
    r=replay(*args)
    assert r['completed']==draw.total-n and r['raw_failures']==len(bill['rows'])
    if tree:
        assert r['branches']['cross_task']>0 and r['branches']['checks']==7
    for key,i,j in [(bill['rows'],1,1),(bill['rows'],2,4),(bill['rows'],3,5),(tape['trace'],9,2),
                    (d['draw_summary']['resets'],4,1)]+([(tape['moves'],4,2)] if tree else []):
        old=key[i,j].clone()
        key[i,j]+=1
        try:
            replay(*args)
        except AssertionError:
            key[i,j]=old
            continue
        raise AssertionError(('missed corruption',i,j))
    print('global replay OK',tree,r['completed'],r['raw_failures'],r['unique_failed_starts'])
    return d,r,risk.numpy()


if __name__=='__main__':
    torch.set_num_threads(1)
    sample(False)
    sample(True)
