"""Preserve exact within-slot dependence, host controls, zeros and tie order."""
import numpy as np

from rank_sensitivity import assess,draw
from search_scoring import contrasts
from test_seed_selection import reject


if __name__=='__main__':
    keys=np.tile((np.arange(40)//2)[None,None,:],(5,5,1))
    names=['a','b','c','d']
    z=np.zeros((*keys.shape,len(names)),dtype=np.int8)
    q=assess(z,keys,names,100)
    assert q['no_positive']==100 and q['method'] is None
    assert all(a['winner'] is None for a in q['omit_one_bank'])
    z[:,0,:2,:2]=1
    z[:,0,:2,2]=-1
    z[2,1,:2,3]=[1,-1]
    boot=draw(z,keys,100)
    assert np.array_equal(boot[:,0],boot[:,1]) and np.all(boot[:,2]==-boot[:,0])
    assert np.all(boot[:,3]==0)
    q=assess(z,keys,names,100)
    assert q['method']=='a' and q['methods'][0]['first_in_draws']+q['no_positive']==100
    assert all(v['winner']=='a' and v['net_on_four']==8 and v['net_on_omitted']==2 for v in q['omit_one_bank'])
    z[0,:,0:6,3]=1
    q=assess(z,keys,names,100)
    assert q['method']=='d' and q['methods'][3]['rank_without_bank']==[3,1,1,1,1]
    rng=np.random.default_rng(35)
    keys=rng.integers(0,20,size=keys.shape)
    z=rng.integers(-1,2,size=z.shape)
    q=assess(z,keys,names,500)
    estimates=contrasts(z,keys,names,reps=500)
    for m,row in zip(names,q['methods'],strict=True):
        a=estimates[m]['macro']
        np.testing.assert_allclose([row['pp'],*row['central']],[a['pp'],*a['interval']],atol=1.e-10,rtol=0)
    reject(lambda:assess(z,keys,['a']*4,100))
    reject(lambda:draw(z,keys[1:],100))
    reject(lambda:draw(2*z,keys,100))
    print('RANK_SENSITIVITY_OK')
