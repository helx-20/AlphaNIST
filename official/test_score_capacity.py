import numpy as np
from score_capacity import accept,scale,estimate


def run():
    s=np.array([0.,.1,.15,.25,.75,1.])
    # Compare cuts exactly on binary representable boundaries.
    a,b=accept(np.array([.1875,.3125,.4375,1.]),4,.125)
    assert a.tolist()==[2,3,4,8] and b.tolist()==[1,1,2,4]
    assert accept(np.array([.5,.5,.5]),2,.2)[1].tolist()==[2,2,1]
    assert accept(np.ones(2),0,.1)[1].tolist()==[1,1]
    assert not len(accept(np.zeros(0),0,.1)[0])
    for n in range(7*len(s)-1):
        c=scale(s,n)
        assert (accept(s,n+50,c)[0]-1).sum()<=n
        if c>1e-6:
            assert (accept(s,n+50,round(c-1e-6,6))[0]-1).sum()>n
    rng=np.random.default_rng(7937)
    t=rng.integers(0,5,(100,200))
    age=rng.integers(0,8,t.shape)
    score=rng.random(t.shape)
    table=estimate(t,age,score)
    assert table==estimate(t,age,score,table['scales'])
    assert table['totals']['resets']==(age==0).sum()
    assert table['totals']['issued']<=table['totals']['capacity']<=table['totals']['resets']//2
    print('SCORE_CAPACITY_OK')


if __name__=='__main__':
    run()
