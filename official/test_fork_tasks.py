"""Fractional ties, eligibility weights, unchanged prediction and missing-cell tests."""
import numpy as np
from fork_tasks_read import fractions,selection,COLS,PRICE
from fork_tasks_stats import cell,rows,resample


def test():
    q=np.r_[np.ones(8),np.zeros(2)]
    v=fractions(q,q)
    np.testing.assert_allclose(v[:8],np.tile([.125,.5,.375],(8,1)))
    np.testing.assert_allclose(v[8:],np.tile([0.,0.,1.],(2,1)))
    np.testing.assert_allclose(fractions(q[::-1],q),v)
    all24=np.arange(24)
    z=np.ones((24,3),bool)
    use,miss=selection(all24,all24,np.ones(24),np.ones(24),['random','raw','ratio'],z,14)
    assert use.all() and not miss.any()
    z[0,1]=False
    try:
        selection(all24,all24,np.ones(24),np.ones(24),['random','raw','ratio'],z,14)
    except AssertionError:
        pass
    else:
        raise AssertionError('wrong member')
    n=48
    x=np.zeros((n,len(COLS)))
    x[:,0]=np.arange(n)%5
    x[:,1]=1.
    x[:,2:4]=[7.,8.]
    x[:,4:7]=[10.*PRICE,8.*PRICE,100.]
    x[:,10]=1.
    x[:,13:16]=[.1,.4,.5]
    x[:,17]=np.repeat([48,240],24)
    x[:,18]=1.
    known=np.zeros((6,3,2))
    base=np.array([1.,5.,5.])
    m=rows(base,x,known,'target').sum((0,1))
    assert np.isclose(m[0],288)
    draw=resample([10,10],321,500)
    assert (draw[:,:10].sum(1)==10).all()
    b=np.tile(base,(20,1))
    obs=np.tile(m,(20,1))
    a,_=cell(obs,b,draw,True)
    assert np.isclose(a['step']['error'],3.) and np.isclose(a['step']['net'],3.) and np.isclose(a['step']['adam'],13.)
    ref=np.tile([576.,576.],(20,1))
    t,_=cell(obs,b,draw,True,ref)
    assert np.isclose(t['step']['error'],1.5) and np.isclose(t['step']['net'],2.5)
    obs[1:]=0.
    one,_=cell(obs,b,draw,True)
    assert one['batches']==1 and one['undefined']>0 and 'pointwise' not in one
    obs[0]=0.
    nil,_=cell(obs,b,draw,True)
    assert nil['undefined']==500 and 'step' not in nil
    print('TASK_FORK_OK')


if __name__=='__main__':
    test()
