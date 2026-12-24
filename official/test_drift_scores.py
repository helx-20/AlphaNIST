"""Boundary resets, partial ties, exposed failures and repeated paths."""
import numpy as np
from drift_scores import periods,marks,tally,describe,overlap


def test():
    v=list(periods(7000))
    assert len(v)==7 and v[:3]==[(0,31650,0),(32000,63650,0),(64001,95650,1)]
    assert v[-1]==(192001,223650,3)
    for i,(first,last,j) in enumerate(v):
        assert first==32000*i+int(i in (2,4,6)) and last+349==(i+1)*32000-1
        assert j==i//2
    # Equal scores form one fractional group within each task.
    task=np.arange(100)%5
    p=np.full(100,.01)
    q=p.copy()
    u=marks(task,p,p)
    np.testing.assert_allclose(u[0],u[1])
    np.testing.assert_allclose(u[:,:,1],[[.01,.1]]*2)
    q[0]=.019
    q[-1]=.001
    r=marks(task,p,q)
    assert abs(r[0,0,0]-1)<1e-12 and abs(r[1,0,0]-.2)<1e-12
    w=np.arange(1,101)
    chk=np.array(overlap(u[0],r[0],w))
    np.testing.assert_allclose(chk[0],[.01,.01*w[1:].sum(),.99,.99*w[1:].sum()])
    rng=np.random.default_rng(808)
    h=rng.integers(1,50,100)
    data=describe(task,p,np.stack([u,r,r]),h,np.stack([h,h]),h*1.,np.stack([h*.25,h*.5]))
    for g in data:
        assert abs(g['prevalence']-.75)<1.e-10
        for mode in ('local','global'):
            assert not np.asarray(g[mode]['overlap'][1])[:,1:3].any()
    when=np.array([0,1,1,3,4,5,6])
    idx=np.array([0,1,1,2,4,5,6])
    slots=np.array([0,1,2,2,1,3,0])
    weights=np.array([1,.25,.25,1.,.5,4/3,1])
    row=dict(when=when,where=idx,birth=when[idx],terminal=when[idx]+349,
             slots=slots,slot=slots[idx],weight=weights,safety=np.array([1,0,1,1,1,0,1]))
    c,raw,den,loss,parts,_=tally([row],1,5,p,p)
    assert parts[0]==dict(first=1,after=6,draws=5,failed=5)
    assert c.sum()==den.sum()==5 and raw.sum()==5
    np.testing.assert_allclose(loss[:,:4],[[0,.75,1,0],[0,.25,0,4/3]])
    # Count a displaced reset in denominator even if its own rollout vanished.
    assert c[2]==2 and raw[:,2].sum()==1
    row['birth']=row['birth'].copy()
    row['birth'][1]=0
    try:
        tally([row],1,5,p,p)
    except AssertionError:
        pass
    else:
        raise AssertionError('mismatched origin accepted')
    print('Boundaries, ties, censored resets, branch weights and score comparisons passed')


if __name__=='__main__':
    test()
