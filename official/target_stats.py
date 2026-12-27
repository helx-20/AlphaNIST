"""Slot-paired differences for policies running the same frozen actor at its native scale."""
import numpy as np
from probe_stats import intervals
from target_policy import AMPS as ADDED
from steer_policy import AMPS as BEFORE
AMPS={'vplus72':BEFORE['vplus72'],**ADDED}
from steer_source import ORIGINAL

SEED=93215
ORDER=(ORIGINAL,'vplus72','vgoal72')
NAMES=('goal_base','goal_two')
PAIRS=((2,0),(2,1))
assert set(ORDER[1:])==set(AMPS)


def differences(x):
    assert x.shape[-1]==3 and np.isfinite(x).all()
    result={k:x[...,a]-x[...,b] for k,(a,b) in zip(NAMES,PAIRS,strict=True)}
    return result


def bootstrap(y,slots,reps):
    assert y.shape==(*slots.shape,3) and y.dtype==np.bool_
    assert slots.dtype.kind in 'iu' and slots.min()>=0 and slots.shape[:2]==(5,5)
    assert reps%100==0 and reps>=100
    rng=np.random.default_rng(SEED)
    r=np.zeros((reps,3))
    for a in range(5):
        for b in range(5):
            unique,ix=np.unique(slots[a,b],return_inverse=True)
            n=np.bincount(ix)
            success=np.stack([np.bincount(ix,weights=q) for q in y[a,b].T],axis=1)
            assert success.shape==(len(n),3)
            for j in range(0,reps,100):
                p=rng.integers(len(n),size=(100,len(n)))
                h=np.stack([np.bincount(v,minlength=len(n)) for v in p]).astype(float)
                count=h@n
                np.testing.assert_array_equal(count,n[p].sum(1))
                r[j:j+100]+=(h@success)/count[:,None]
    return r*4.


def analyze(z,slots,reps=5000):
    assert z.shape==(*slots.shape,3) and z.dtype.kind in 'iu' and np.isin(z,[0,1,2]).all()
    y=z==0
    rates=y.mean((0,1,2))*100.
    d=intervals(differences(rates),differences(bootstrap(y,slots,reps)),NAMES)
    for key,(a,b) in zip(NAMES,PAIRS,strict=True):
        # Rows are reference outcomes. Columns are new outcomes.
        from_to=np.stack([np.bincount((u*3+v).ravel().astype(int),minlength=9).reshape(3,3)
                          for u,v in zip(z[...,b].transpose(1,0,2),z[...,a].transpose(1,0,2),strict=True)])
        assert (from_to.sum((1,2))==slots.size//5).all()
        change=y[...,a].astype(np.int8)-y[...,b].astype(np.int8)
        np.testing.assert_array_equal(change.sum((0,2)),from_to[:,:,0].sum(1)-from_to[:,0].sum(1))
        net=int(change.sum())
        item=d['items'][key]
        assert abs(item['pp']-net*100./slots.size)<1.e-10
        item.update(left=ORDER[a],right=ORDER[b],net=net,
                    gained=int((change>0).sum()),lost=int((change<0).sum()),
                    by_task=change.sum((0,2)).tolist(),by_bank=change.sum((1,2)).tolist(),
                    safety=int((z[...,a]==1).sum()-(z[...,b]==1).sum()),
                    timeout=int((z[...,a]==2).sum()-(z[...,b]==2).sum()),
                    reference_to_variant=from_to.tolist())
        assert item['net']==item['gained']-item['lost']==-item['safety']-item['timeout']
    return dict(**d,order=ORDER,primary=NAMES[0],passed=d['items'][NAMES[0]]['direction']=='positive',
                better_than_budget=d['items'][NAMES[1]]['direction']=='positive',
                draws=reps,seed=SEED,strata=25)



def attribution(z,first):
    """Group net changes relative to the earlier, budgeted version. All rates use the full denominator."""
    assert z.ndim==4 and z.shape==(*first.shape,3) and z.shape[:2]==(5,5)
    assert first.dtype.kind in 'iu' and (first>=0).all() and (first<=350).all()
    groups=[]
    old,new=z[...,1],z[...,2]
    for lo,hi in [(0,0),(1,32),(33,64),(65,128),(129,350)]:
        keep=(lo<=first)&(first<=hi)
        n=int(keep.sum())
        table=np.bincount((3*old[keep]+new[keep]).astype(int),minlength=9).reshape(3,3)
        gained=int(table[1:,0].sum())
        lost=int(table[0,1:].sum())
        assert table.sum()==n
        net=gained-lost
        task=np.sum(((new==0).astype(int)-(old==0))*keep,axis=(0,2))
        assert task.sum()==net
        groups.append(dict(steps=[lo,hi],n=n,net=net,gained=gained,lost=lost,pp=100.*net/first.size,
                           by_task=task.tolist(),table=table.tolist()))
    assert sum(g['n'] for g in groups)==first.size
    assert sum(g['net'] for g in groups)==int((new==0).sum()-(old==0).sum())
    return groups
