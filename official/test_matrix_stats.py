"""Protect the estimand, signs, paired resampling and zero-variance rows."""
import numpy as np
from matrix_stats import table,PAIRS,TERMS,analyze,decision,MACHINES,POLICIES,LAWS


def main():
    x=np.zeros((2,5,8))
    x[0,:,4]=[120.,82.,63.,75.,63.]
    x[1,:,4]=[400.,302.,270.,310.,270.]
    x[0,:,0]=19.
    x[0,:,1]=np.array([19.,13.,14.,15.,14.])
    z=table(x)
    np.testing.assert_allclose(z[0,:8],np.array([19,57,0,7,45,19,38,12])*100.)
    np.testing.assert_allclose(z[0,8:],[-600.,-500.,-400.,-500.])
    np.testing.assert_allclose(z[1,:8],np.array([32,130,0,-8,90,32,98,40])*100.)
    rng=np.random.default_rng(76)
    blocks={k:rng.normal(size=(64,2,12)) for k in MACHINES}
    for a in blocks.values():
        a-=a.mean(0)
        a[:,:,0:2]+=3.
        a[:,:,2]=0.
    d=analyze(blocks,['b3-three'],1000)
    assert d['family']==48 and d['active']==44 and len(d['identical'])==4
    assert decision(d)==dict(mass_ok=True,test_b3=True,direction=False)
    for a in blocks.values():
        a[:,:,3]=0.
    d=analyze(blocks,['b3-three','b2-two'],500)
    assert d['active']==40 and len(d['identical'])==8
    assert all(d['items'][k]['joint']==[0.,0.] for k in d['identical'])
    blocks['hold'][0,0,2]=1.
    try: analyze(blocks,['b3-three'],500)
    except AssertionError: pass
    else: raise AssertionError('false identity')
    blocks['hold'][0,0,2]=0.
    blocks['check'][:,1,8]+=5.
    d=analyze(blocks,['b3-three','b2-two'],500)
    assert decision(d)==dict(mass_ok=False,test_b3=False,direction=False)
    print('PASS 48 contrasts, paired unit, two distributions, identity rows and decision veto')


if __name__=='__main__':
    main()
