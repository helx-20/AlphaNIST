"""Check split ancestry, roulette stops and local normalization without training."""
import numpy as np
from grow_loss_replay import reach,redirect,block,FACTORS,RELAXED


def example():
    live=np.arange(17)
    unit=np.full(17,2,dtype=np.int8)
    levels=[unit.copy()]
    edges={}
    edges[1]=redirect(unit,live,np.array([[0,1,2,3,4]]))
    levels.append(unit.copy())
    assert unit[:5].tolist()==[1,1,3,3,3] and live[1]==0
    edges[2]=redirect(unit,live,np.array([[1,5,6,7,8]]))
    assert unit[1]==unit[5]==0 and live[5]==0
    levels.extend([unit.copy() for _ in range(2)])
    done=np.zeros((4,17),bool)
    done[1,9]=done[2,5]=done[3,0]=done[3,9]=True
    failed=done.copy()
    failed[1,9]=False
    r=reach(done,failed,edges)
    assert r[:,0].tolist()==[.75,1.,1.,1.]
    assert r[:,1].tolist()==[0.,.5,0.,0.]
    assert r[:,5].tolist()==[0.,0.,1.,0.] and r[:,9].tolist()==[0.,0.,1.,1.]
    # A copy at the first step does not reach into a previous rollout.
    assert np.array_equal(reach(done[1:],failed[1:],{0:edges[1],1:edges[2]}),r[1:])
    levels=np.stack(levels)
    tasks=np.broadcast_to(np.arange(17)%5,levels.shape)
    base=np.full_like(levels,.625,dtype=np.float32)
    z,raw,w,w1=block(tasks,levels,base,done,failed,edges)
    assert np.array_equal(raw,base*FACTORS[levels])
    expected=base*RELAXED[levels]
    expected=expected.astype(np.float64)
    assert np.array_equal(w1,(expected/expected.mean()).astype(np.float32))
    np.testing.assert_allclose(z[0].sum((1,2)),done.size,rtol=1.e-7)
    for i,v in enumerate((np.ones_like(w),w,w1)):
        np.testing.assert_allclose(z[1:,i].sum((1,2)),[v[failed].sum(),(v*r).sum(),v[r>0].sum()],rtol=2.e-7)
    assert np.all(w1[levels<2]>w[levels<2]) and np.all(w1[levels>=2]<w[levels>=2])


def fan4():
    live=np.arange(13)
    u=np.full(13,2,dtype=np.int8)
    e=redirect(u,live,np.array([[0,1,2,3,4],[0,5,6,7,8],[0,9,10,11,12]]))
    assert u.tolist()==[0]+[0,3,3,3]*3
    x=np.zeros((2,13),bool)
    x[1,5]=True
    assert reach(x,x,{1:e})[0].sum()==.25
    for m in ([[0,1,2,3,4]],[[12,2,3,4,5]],[[1,1,1,3,4]]):
        try:
            redirect(u.copy(),live.copy(),np.asarray(m))
        except AssertionError:
            continue
        raise AssertionError(m)


if __name__=='__main__':
    example()
    fan4()
    print('PASS fixed-trajectory loss replay')
