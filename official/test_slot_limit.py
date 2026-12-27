"""Small witnesses for Cauchy's floor, the pooling identity, and input alignment."""
import numpy as np
from slot_limit import describe,metric
from slot_limit_read import reduce_data


def expect_error(f):
    try:
        f()
    except AssertionError:
        return
    raise AssertionError


def main():
    q=np.array([.2,.4,.1,.3])
    a=np.array([0,0,1,2])
    b=np.array([0,1,0,1])
    c=np.array([8,2,25,1])
    v=np.array([[8.,12.],[50.,50.],[25.,18.],[100.,6.]])
    x=np.array([[2,33,33,30],[2,3,150,56]])
    y=reduce_data(a,c,v,b,x,4)
    rows=np.stack([y]*7)
    z=describe(rows,q,0)
    assert z['one']==0 and z['distinct_sources']==3 and z['slots']==3
    # Slot totals C=(10,25,1); V=(58,25,100). Per-path allocation is optimistic.
    target=(np.sqrt(580.)+25+10)**2/(36*183)
    for r in [z,z['first3']]:
        np.testing.assert_allclose(r['ratio'],target)
        np.testing.assert_allclose(r['by_file'],target)
        assert r['by_path']<target
    assert z['root_gap']==0
    h=metric(rows[:1],q,1)
    assert h['ratio']>=h['by_path']
    rows[1]=rows[1,[2,0,1,3]]
    p=metric(rows,q,0,True)
    assert p['root_gap']>0 and p['ratio']>p['by_file']
    # Any slot-law multiplier has a value no lower than the closed-form optimum.
    rng=np.random.default_rng(80)
    for _ in range(100):
        w=np.exp(rng.normal(size=4))
        cost=(rows[:,:,1]*w).sum()*(rows[:,:,2]/w).sum()
        assert cost>=p['current']*p['ratio']
    expect_error(lambda:reduce_data(a,c,v,b,x+1,4))
    expect_error(lambda:reduce_data(a,c,-v,b,-x,4))
    expect_error(lambda:reduce_data(a+3,c,v,b,x,4))
    print('pooling checked across repeated slots, unobserved slots, shuffles and 100 alternatives')


if __name__=='__main__':
    main()
