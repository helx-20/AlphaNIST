"""Slot multiplicity, bank strata, paired dependence and strict decision tests."""
import numpy as np
from matched import compare
from search_screen import select
from search_scoring import contrasts,decide,confirmation,completion


def same_samples():
    rng=np.random.default_rng(2026)
    slots=rng.integers(0,31,(5,128))
    a,b=rng.integers(0,2,(2,5,128))
    ref=compare(a,b,slots)
    x=np.stack([b-a,a-b,np.zeros_like(a)],axis=-1)
    r=contrasts(x[None],slots[None],['forward','backward','same'])
    for k in ref:
        for field in ('pp','interval'):
            np.testing.assert_allclose(r['forward'][k][field],ref[k][field],atol=1.e-11)
        np.testing.assert_allclose(r['backward'][k]['interval'],-np.array(ref[k]['interval'])[::-1],atol=1.e-11)
        assert r['same'][k]=={'pp':0.,'interval':[0.,0.]}


def strata():
    slots=np.zeros((4,5,4096),dtype=np.int64)
    z=np.zeros_like(slots)
    z[0,0,:]=1
    q=contrasts(z[:,:,:,None],slots,['a'],reps=200)
    np.testing.assert_allclose(q['a']['macro']['interval'],[5.,5.])
    assert q['a']['macro']['pp']==5.
    assert q['a']['other_four']==dict(pp=6.25,interval=[6.25,6.25])
    shifted=contrasts(np.roll(z,4,axis=1)[:,:,:,None],slots,['b'],reps=200)['b']
    assert shifted['macro']==q['a']['macro']
    assert shifted['other_four']==dict(pp=0.,interval=[0.,0.])
    assert shifted['rj45']==dict(pp=25.,interval=[25.,25.])
    # If two paired contrasts are opposites the pooled interval must vanish.
    slots[:,:,2048:]=1
    d=slots.copy()
    opposite=confirmation(dict(start=z,c1=z,m1=d,c2=d,m2=z),slots)
    assert opposite['contrasts']['pooled']['macro']=={'pp':0.,'interval':[0.,0.]}
    assert not opposite['passed']
    assert opposite['contrasts']['pooled']['other_four']==dict(pp=0.,interval=[0.,0.])
    # Two wins entirely on RJ45 must still score with all five tasks in the primary test.
    rj=np.roll(z,4,axis=1)
    one=confirmation(dict(start=z,c1=z*0,m1=rj,c2=z*0,m2=rj),slots)
    assert one['passed'] and one['contrasts']['pooled']['macro']['pp']==5.
    assert one['contrasts']['pooled']['other_four']['interval']==[0.,0.]
    yes=confirmation(dict(start=z,c1=z,m1=d,c2=z,m2=d),slots)
    assert yes['passed'] and yes['net_success']==[36864,36864]
    assert yes['switches'][0][0]=={'won':8192,'lost':2048,'net':6144}
    assert yes['omit_one_table_pp'][0]==50.
    assert opposite['omit_one_table_pp']==[0.]*4


def times():
    clean=np.ones((8,2560),dtype=bool)
    length=np.repeat([100,101,201,350,351],512)[None].repeat(8,0)
    clean[:2,2048:]=False
    c=completion(clean,length)
    assert c['100']==[4096,0,0,0,0] and c['200']==[4096,4096,0,0,0]
    assert c['350']==[4096,4096,4096,4096,0] and c['375'][-1]==3072
    length[1,1]=376
    try:
        completion(clean,length)
    except AssertionError:
        return
    raise AssertionError('accepted a trial beyond the evaluation horizon')


def choices():
    assert select(dict(split=0,mean=-2)) is None
    assert select(dict(split=7,mean=7))=='split'
    assert select(dict(split=7,mean=8))=='mean'
    assert not decide([-1,100],[.1,.7])
    assert not decide([0,100],[.1,.7])
    assert not decide([1,100],[0.,.7])
    assert decide([1,100],[.001,.7])


if __name__=='__main__':
    same_samples()
    times()
    strata()
    choices()
    print('SEARCH_SCORING_OK')
