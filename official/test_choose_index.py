"""Synthetic histories include simultaneous reads/write, delayed closes, timeouts and replacement."""
import numpy as np
import torch
from choose_index import Index
from choose_check import Check


def boundary(less):
    obs=Index(80,5,'cpu',83,less)
    obs.src[:]=torch.arange(5)+12
    obs.clock.fill_(342)
    obs.closed[:]=torch.tensor([0,1,2,3,5])
    obs.lost[:]=torch.tensor([0,1,0,1,5])
    slot=torch.arange(5).repeat_interleave(16)
    obs.next=torch.tensor([q*2**29+t for q in range(8) for t in (0,2**29-1)]*5)
    choice=obs.pick(slot)
    p=[4,4,1 if less else 4,7,1]
    wanted=[342*int(x<n) for n in p for x in range(8) for _ in (0,1)]
    assert choice.tolist()==wanted and obs.classes[0].tolist()==slot.tolist()
    obs.begin(torch.arange(80))
    assert torch.equal(obs.active,torch.where(choice>0,obs.src[slot],-1))


def trial(less):
    n,m,ticks,seed=70,16,1000,80
    rng=np.random.default_rng(9281)
    toss=np.random.Generator(np.random.PCG64(907000+seed))
    task=np.arange(m)%5
    slots=rng.integers(0,m,n)
    age=np.zeros(n,dtype=np.int64)
    state=Index(n,m,'cpu',seed,less)
    start=np.arange(n)
    at=[start]
    picks=[slots.copy()]
    trace=[]
    read=np.full(n,-1,dtype=np.int64)
    stamp=np.full(m,-1,dtype=np.int64)
    height=np.zeros(m,dtype=np.int64)
    known={}
    totals=np.zeros(5,dtype=np.int64)
    changed=duplicate=tied=late=expired=clear=0
    def tt(x):
        return torch.from_numpy(x)
    for t in range(ticks):
        off=state.offset.numpy().copy()
        cap=age+off==349
        unsafe=(rng.random(n)<.05)&(slots>0)
        won=(rng.random(n)<.06)&(slots>0)
        # Exercise long-lived archives and timeout when prior + length = 350.
        if t==336:
            unsafe[slots==0]=True
        done=won|unsafe|cap
        bad=unsafe|(cap&~won)
        assert (bad<=done).all()
        fail=np.flatnonzero(bad)
        ids=np.flatnonzero(done)
        new=rng.integers(0,m,len(ids))
        if len(ids):
            at.append(ids+(t+1)*n)
            picks.append(new)
        index=ids+t*n
        trace.append((slots.copy(),age.copy(),fail,unsafe[fail],index))
        u=toss.integers(2**32,size=len(ids),dtype=np.uint32)
        chosen=np.full(len(new),-1,dtype=np.int64)
        expected=np.zeros_like(chosen)
        mask=np.full_like(chosen,-1)
        for j,s in enumerate(new):
            if height[s]==0:
                continue
            old=known[stamp[s]]
            g=len(old) if len(old)<2 else 4 if all(old) else 2 if not any(old) else 3
            mask[j]=g
            totals[g]+=1
            p=(4,4,1 if less else 4,7,1)[g]
            if int(u[j])<p*2**29:
                expected[j]=height[s]
                chosen[j]=stamp[s]
            duplicate+=int(s in new[:j])
            tied+=int(stamp[s] in read[ids])
        if len(ids):
            new_offset=state.pick(tt(new))
            assert np.array_equal(new_offset.numpy(),expected)
            assert np.array_equal(state.classes[-1].numpy(),mask)
            assert np.array_equal(state.log[-1][:,0].numpy(),chosen)
        for x in ids:
            if read[x]>=0:
                late+=int(stamp[slots[x]]!=read[x])
                known[read[x]].append(bool(bad[x]))
            expired+=int(cap[x] and not unsafe[x] and not won[x])
        for x in ids[::-1]:
            if off[x] or not unsafe[x]:
                continue
            s=slots[x]
            clear+=int(height[s]>0 and age[x]+1<=8)
            stamp[s]=(t+1)*n-1-x
            known[stamp[s]]=[]
            height[s]=max(0,age[x]+1-8)
        changed+=int(np.sum((chosen>=0)&(chosen!=stamp[new])))
        state.finish(tt(slots),tt(done),tt(bad))
        state.put(t,tt(slots),tt(age),tt(unsafe))
        if len(ids):
            state.begin(tt(ids))
            state.offset[tt(ids)]=new_offset
        assert np.array_equal(state.src.numpy(),stamp)
        assert np.array_equal(state.clock.numpy(),height)
        for i,k in enumerate(stamp):
            assert state.closed[i]==len(known.get(k,[]))
            assert state.lost[i]==sum(known.get(k,[]))
        age+=1
        age[ids]=0
        slots[ids]=new
        read[ids]=chosen
        assert np.array_equal(state.active.numpy(),read)
    assert totals.min()>10 and min(changed,duplicate,tied,late,expired,clear)>0
    at,picks=map(np.concatenate,(at,picks))
    cut=np.searchsorted(at,n*np.arange(ticks+2))
    log=torch.cat(state.log)
    used=log[:,1]>0
    prev=np.zeros(n,bool)
    crossed=0
    for batch in range(1,ticks+1):
        i=slice(cut[batch],cut[batch+1])
        r=at[i]%n
        z=used[i.start-n:i.stop-n].numpy()
        crossed+=int((prev[r]&~z).sum())
        prev[r]=z
    proof=dict(rows=log,classes=torch.cat(state.classes),entered=int(used[:cut[-2]-n].sum()),count=int(used.sum()),
               offset_sum=int(log[:,1].long().sum()),width=3000,max_error=torch.zeros(72),back_to_regular=crossed)

    def validate(source,mode):
        check=Check(source,seed,n,task,at,picks,mode)
        check.ticks=ticks
        for t,(s,a,b,f,_) in enumerate(trace):
            i=slice(cut[t],cut[t+1])
            check.before(t,i,at[i]%n,s,a)
            check.close(t,slice(cut[t+1],cut[t+2]),s,a,b,f)
        return check.report()
    out=validate(proof,less)
    assert out['overwritten']==late
    for flag in ('classes','rows','other'):
        p=dict(proof)
        if flag=='classes':
            p[flag]=p[flag].clone()
            p[flag][-1]+=1
        elif flag=='rows':
            p[flag]=p[flag].clone()
            p[flag][np.flatnonzero(used.numpy())[0],1]+=1
        try:
            validate(p,not less if flag=='other' else less)
        except AssertionError:
            continue
        raise AssertionError(flag)
    print('less',less,'offers',totals,'obsolete',late,'same tick read/write',changed,'same tick close/read',tied)


if __name__=='__main__':
    for less in [False,True]:
        boundary(less)
        trial(less)
