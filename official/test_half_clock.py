"""Synthetic histories include simultaneous reads/write, delayed closes, timeouts and replacement."""
import numpy as np
import torch
from half_index import Index,frame,BACK
from half_check import Check


def boundary(wide):
    # Every possible origin, phase, and independent 1/8 interval.
    n=torch.arange(1,351)
    b=torch.tensor([j-j//2 if j<=8 else 24 if wide and j>=33 else 8 for j in n])
    for i in range(BACK):
        t=BACK*20+i
        loc=frame(i,n-1,wide)
        assert torch.equal(loc,(t-b)%BACK)
    ix=Index(2800,350,'cpu',82,wide)
    ix.src[:]=torch.arange(350)
    ix.origin[:]=n
    ix.clock[:]=(n-b).clamp_min(0)
    ix.next=torch.arange(8,dtype=torch.int8).repeat(350)
    z=ix.pick(torch.arange(350).repeat_interleave(8)).reshape(350,8)
    assert torch.equal(z,(n-b).clamp_min(0)[:,None]*(torch.arange(8)[None,:]<torch.where(n>32,7 if wide else 4,4)[:,None]))


def trial(wide):
    n,m,ticks,seed=70,16,1000,80
    rng=np.random.default_rng(9281)
    toss=np.random.Generator(np.random.PCG64(907000+seed))
    task=np.arange(m)%5
    slots=rng.integers(0,m,n)
    age=np.zeros(n,dtype=np.int64)
    state=Index(n,m,'cpu',seed,wide)
    start=np.arange(n)
    at=[start]
    picks=[slots.copy()]
    trace=[]
    read=np.full(n,-1,dtype=np.int64)
    stamp=np.full(m,-1,dtype=np.int64)
    height=np.zeros(m,dtype=np.int64)
    known={}
    totals=np.zeros(2,dtype=np.int64)
    original=np.zeros(m,dtype=np.int64)
    ages=np.zeros((7,5,2),dtype=np.int64)
    closed=np.zeros((7,5,5),dtype=np.int64)
    cleared=np.zeros(m,bool)
    reusable=np.zeros(m,bool)
    changed=duplicate=tied=late=expired=clear=0
    def tt(x):
        return torch.from_numpy(x)
    for t in range(ticks):
        off=state.offset.numpy().copy()
        for lane in range(n):
            o=known.get(read[lane],0)
            band=sum(o>=v for v in (2,8,9,33,40,56))
            ages[band,task[slots[lane]],int(age[lane]+off[lane]>=32)]+=1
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
        for j,s in enumerate(new):
            if height[s]==0:
                continue
            g=int(original[s]>32)
            totals[g]+=1
            p=4+3*g*int(wide)
            if int(u[j])<p*2**29:
                expected[j]=height[s]
                chosen[j]=stamp[s]
            duplicate+=int(s in new[:j])
            tied+=int(stamp[s] in read[ids])
        if len(ids):
            new_offset=state.pick(tt(new))
            assert np.array_equal(new_offset.numpy(),expected)
            assert np.array_equal(state.log[-1][:,0].numpy(),chosen)
        for x in ids:
            o=known.get(read[x],0)
            g=sum(o>=v for v in (2,8,9,33,40,56))
            a=off[x]+age[x]+1
            label=(1 if a<o else 2 if a==o else 3) if unsafe[x] else (0 if won[x] else 4)
            closed[g,task[slots[x]],label]+=1
            if read[x]>=0:
                late+=int(stamp[slots[x]]!=read[x])
            expired+=int(cap[x] and not unsafe[x] and not won[x])
        for x in ids[::-1]:
            if off[x] or not unsafe[x]:
                continue
            s=slots[x]
            clear+=int(height[s]>0 and age[x]==0)
            stamp[s]=(t+1)*n-1-x
            known[stamp[s]]=original[s]=age[x]+1
            k=original[s]
            height[s]=k//2 if k<=8 else k-(24 if wide and k>32 else 8)
            cleared[s]|=height[s]==0
            reusable[s]|=height[s]>0
        changed+=int(np.sum((chosen>=0)&(chosen!=stamp[new])))
        k=state.put(t,tt(slots),tt(age),tt(unsafe))
        v=frame((t+1)%BACK,tt(age)[k],wide)
        assert np.array_equal(v.numpy(),(t-tt(age)[k].numpy()+height[slots[k.numpy()]])%BACK)
        if len(ids):
            state.offset[tt(ids)]=new_offset
        assert np.array_equal(state.src.numpy(),stamp)
        assert np.array_equal(state.clock.numpy(),height)
        assert np.array_equal(state.origin.numpy(),original)
        age+=1
        age[ids]=0
        slots[ids]=new
        read[ids]=chosen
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
    proof=dict(rows=log,entered=int(used[:cut[-2]-n].sum()),count=int(used.sum()),
               offset_sum=int(log[:,1].long().sum()),width=3000,max_error=torch.zeros(72),back_to_regular=crossed)

    def validate(source,mode):
        check=Check(source,seed,n,task,at,picks,mode)
        check.ticks=ticks
        for t,(s,a,b,f,_) in enumerate(trace):
            i=slice(cut[t],cut[t+1])
            check.before(t,i,at[i]%n,s,a)
            check.close(t,slice(cut[t+1],cut[t+2]),s,a,b,f)
        return check.report()
    out=validate(proof,wide)
    assert out['half']['lead']==(24 if wide else 8)
    np.testing.assert_array_equal(out['half']['steps'],ages)
    np.testing.assert_array_equal(out['half']['closed'],closed)
    assert closed[1:3,:,1:4].sum((0,1)).min()>0
    assert closed[1:3,:,0].sum()>0
    for key,mask in [('short_distinct',cleared),('eligible_distinct',reusable)]:
        np.testing.assert_array_equal(out[key],np.bincount(task[mask],minlength=5))
    for flag in ('source','rows','other'):
        p=dict(proof)
        if flag=='source':
            p['rows']=p['rows'].clone()
            p['rows'][np.flatnonzero(used.numpy())[0],0]+=1
        elif flag=='rows':
            p[flag]=p[flag].clone()
            p[flag][np.flatnonzero(used.numpy())[0],1]+=1
        try:
            validate(p,not wide if flag=='other' else wide)
        except AssertionError:
            continue
        raise AssertionError(flag)
    print('wide',wide,'offers',totals,'obsolete',late,'same tick read/write',changed,'same tick close/read',tied)


if __name__=='__main__':
    for wide in [False,True]:
        boundary(wide)
        trial(wide)
