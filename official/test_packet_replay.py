"""Synthetic complete four-rollout replay, log closure and corruptions."""
from unittest.mock import patch
import numpy as np
import torch
import packet_replay as q
from packet_rollout import number,local
from packet_state import cut,ident,METHODS
from risk_coverage import FIELDS
from tree_slots import SLOT_FIELDS


def rejected(fn):
    try:
        fn()
    except (AssertionError,IndexError):
        return
    raise AssertionError('corruption accepted')


def main():
    n=q.WIDTH
    size=q.SIZE
    lanes=np.arange(n)
    tasks=np.arange(size)%5
    # Random lane order, resets inside segments, between segments and at the cutoff.
    rng=np.random.default_rng(21288)
    t=np.arange(128)[:,None]
    reset=(rng.random((129,n))<.075)
    reset[0]=True
    reset[32,:300]=True
    reset[128,:500]=True
    at=np.concatenate([k*n+rng.permutation(np.where(v)[0]) for k,v in enumerate(reset)])
    labels=rng.integers(size,size=len(at))
    c=np.searchsorted(at//n,np.arange(130))
    roots=np.empty((128,n),int)
    slots=np.empty_like(roots)
    for j in range(128):
        roots[j]=roots[j-1] if j else -1
        slots[j]=slots[j-1] if j else -1
        sl=slice(c[j],c[j+1])
        roots[j,at[sl]%n]=at[sl]
        slots[j,at[sl]%n]=labels[sl]
    prev=tuple(np.full(n,-1) for _ in range(2))
    for j in (0,1,2,3):
        # Also check carry on blocks with no new starts.
        if j:
            empty=q.physical(prev,np.array([],int),np.array([],int),128*j,n)
            assert np.array_equal(empty[0],np.tile(prev[0],(128,1)))
        prev=(roots[j*32+31],slots[j*32+31])
    weights=np.stack([rng.uniform(.3,1.8,size) for _ in range(2)]).astype(np.float32)
    z=weights[(roots//n>47).astype(int),slots].astype(float)
    trace=np.stack([slots@(lanes+1),roots@(lanes+1),np.full(128,12*(lanes+1).sum()),
                    (t-roots//n)@(lanes+1),z.sum(1),(z*z).sum(1)],1)
    fail=reset[1:] & (rng.random((128,n))<.17)
    pick=number(1)
    ids=np.random.default_rng(local(1,0)+10).permutation(4*n).reshape(4,n)
    by=np.zeros((4,2,5),int)
    groups=np.empty(4*n,int)
    groups[ids]=np.arange(4)[:,None]
    g=np.repeat(groups.reshape(4,n),32,axis=0)
    np.add.at(by,(g,fail.astype(int),tasks[slots]),1)
    used=g==pick
    selected=np.where((used&fail).ravel())[0]
    rng.shuffle(selected)
    w=z.ravel()[selected]
    scale=w*n*32/z[used].sum()
    rows=np.stack([selected,roots.ravel()[selected],slots.ravel()[selected],np.ones(len(w)),w,scale,np.round(scale)],1)
    views=np.zeros((3,size,len(SLOT_FIELDS)),int)
    for j,mask in enumerate([np.ones_like(fail),reset[1:],fail,fail]):
        views[1,:,j]=np.bincount(slots[mask],minlength=size)
    d=dict(seed=80,bank='fixture',ticks=128,mode='control',slots=dict(counts=torch.from_numpy(views),fields=list(SLOT_FIELDS),cells=torch.from_numpy(tasks)))
    tape=dict(seed=80,bank='fixture',trace=torch.from_numpy(trace))
    bill=dict(ticks=128,fields=list(FIELDS),step_draws=torch.tensor([[n*32,n*32,0]]),loss=True,n=n,rows=torch.from_numpy(rows))
    step=dict(step=1,which=pick,seed=local(1,0),orders=torch.from_numpy(ids),groups=torch.from_numpy(by),proof='4'*64,used='2'*64,
              error=[0.]*4,avg=.2,sd=.1,mass=z.mean(),weight=z[used].sum(),dim=5,scores={k:[.09,.01] for k in ['balance','shuffle','time']})
    book=dict(ticks=128,updates=1,rank=0,method='shuffle',rows=[step])
    from types import SimpleNamespace
    dx=np.where((reset[1:] & (roots//n<17)).ravel())[0]
    meta=np.stack([dx,roots.ravel()[dx],slots.ravel()[dx],1+(dx-roots.ravel()[dx])//n,
                   np.zeros(len(dx),int),fail.ravel()[dx].astype(int),z.ravel()[dx].astype(np.float32).view(np.int32),
                   tasks[slots.ravel()[dx]],np.full(len(dx),12)],1)
    series=dict(ends=[47],meta=[[meta]],cohorts=[SimpleNamespace(start=0,stop=17,at=47)])
    def run():
        with patch.object(q,'table',return_value=(at,labels,c,weights)):
            return q.replay(d,tape,bill,book,None,series)
    r,_=run()
    assert r['selected_failures']==len(w) and r['selected']==n*32 and r['checked_fit_roots']==len(dx)
    for a,idx in [(ids,(0,0)),(by,(1,0,0)),(rows,(3,0)),(rows,(5,1)),(rows,(6,5)),(trace,(30,2)),
                  (views,(1,3,1)),(meta,(0,2))]:
        old=a[idx]
        a[idx]+=1
        rejected(run)
        a[idx]=old
    assert run()[0]==r
    for k in METHODS:
        for u in (36,1000,2000):
            tag,n0,arm=ident(k,84000+u)
            assert tag.startswith(k.capitalize()+'Growplain') and n0==(36 if u==36 else 2000) and arm=='control'
            s=f'VERIFIED /dir/model_{84000+u}.pt {u*128} {u*128+100}\n'.encode()
            assert cut(s+b'extra\n',84000+u)==s
            rejected(lambda:cut(s+s,84000+u))
    from packet_state import stream_match,SEEDS
    from copy import deepcopy
    aa=[dict(seed=s,actions=list(range(32)),before=list(range(32)),after=list(range(1,33)),update=44) for s in SEEDS]
    bb=deepcopy(aa)
    bb[0]['actions'][1]=-1
    assert stream_match(aa,bb)[0]==dict(seed=80,changed=1,first=1)
    for key,j in [('actions',0),('before',31),('after',12)]:
        cc=deepcopy(bb)
        cc[1][key][j]=-1
        rejected(lambda:stream_match(aa,cc,False))
    bb[0]['update']=33
    rejected(lambda:stream_match(aa,bb))
    stream_match(aa,bb,False)
    from packet_begin import checked
    def try_guard(seed,change=None):
        log=[]
        emit=checked(lambda *r:log.append(r),aa)
        for j in range(32):
            emit('GROW_ACTION',seed,j,j if change!=('before',j) else -1,j+1,-1 if j or change=='first' else j)
        emit('GROW_BEFORE_UPDATE',seed,43 if change=='end' else 44)
        assert log[-1]==('PACKET_STREAM_OK',seed,32)
    for seed in SEEDS:
        try_guard(seed)
        for change in ('first','end',('before',31)):
            try:
                try_guard(seed,change)
            except RuntimeError as e:
                assert 'random stream mismatch' in str(e)
            else:
                raise AssertionError('RNG mismatch accepted')
    print('4x32 replay, 8 corruptions, 6 log cutoffs passed')


if __name__=='__main__':
    main()
