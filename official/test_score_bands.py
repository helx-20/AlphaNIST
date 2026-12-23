from score_bands import grouping,measure,sample,summarize,top,signature
from rank_sensitivity import draw
import numpy as np


def test():
    risk=np.zeros(100)
    risk[:6]=1.
    risk[6:22]=.5
    weights,row=top(risk)
    assert row==dict(cut=.5,above=6,equal=16,fraction=.25)
    assert weights.sum()==10 and np.all(weights[:6]==1) and np.all(weights[6:22]==.25)
    for bad in (np.array([]),np.ones(11),np.full(10,np.nan),np.full(10,1.1)):
        try:
            top(bad)
        except AssertionError:
            continue
        raise AssertionError('invalid score')
    g=np.random.default_rng(417)
    ids=g.integers(0,16,(5,5,40))
    y=g.integers(0,3,(2,2,*ids.shape))
    x=np.ones(ids.shape)*.03
    w,p=grouping(x)
    assert all((a==.1).all() for a in w.values())
    assert p['global']['weight']==p['by_task']['weight']
    stats=summarize(y,ids,w,100)
    assert abs(stats['groups']['global']['difference'])<1.e-10
    np.testing.assert_allclose(stats['groups']['global']['ci_difference'],0,rtol=0,atol=1.e-9)
    z=g.integers(-1,2,(*ids.shape,3))
    np.testing.assert_allclose(sample(z,ids,200)*100,draw(z,ids,200),rtol=0,atol=1.e-11)
    x[:,0]=1
    w,p=grouping(x)
    assert p['global']['mass']==[100,0,0,0,0] and p['by_task']['mass']==[20]*5
    assert signature(w['global'])!=signature(w['by_task'])
    y.fill(0)
    y[:,0,0,0,0:4]=1
    y[0,1,0,1,0:2]=2
    z=summarize(y,ids,w,100)
    assert z['overall']['net']==3 and z['groups']['global']['uniform_share']==.5
    a=z['groups']['global']['high']
    assert a['won']==a['net']==2 and a['lost']==0
    assert np.isclose(z['groups']['by_task']['uniform_share'],.1)
    assert measure(y,np.ones_like(x))['less_timeout']==-1
    assert summarize(y[:,::-1],ids,w,100)['overall']['net']==-3


if __name__=='__main__':
    test()
    print('score bands OK')
