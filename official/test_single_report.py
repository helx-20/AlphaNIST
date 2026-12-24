"""Check strata, marginal gains, source grouping and paired differences."""
import numpy as np
from single_report import TIMES,draws,savings,report


def main():
    ix=draws(16)
    assert ix.shape==(10000,64) and ((0<=ix)&(ix<64)).all()
    assert (ix%4==np.arange(64)%4).all()
    assert (np.bincount(ix.flatten())>0).all()
    arms={'current':[],'weighted':[]}
    for i in range(64):
        a=np.zeros((5,13))
        a[:,1]=np.arange(5)
        a[:,2]=[.499,.5,1,1.4999,1.5]
        a[:,8]=[4,2,2,2,2]
        a[:,9]=[9,i,3,4,5]
        a[:,10]=[6,2,2,2,2]
        a[:,11]=[4,2,2,2,2]
        np.testing.assert_array_equal(savings(a,'extra'),[1,2,3,2,1])
        np.testing.assert_array_equal(savings(a,'first'),[1,1,6,4,2])
        np.testing.assert_array_equal(savings(a,'four'),[1,3,9,6,3])
        np.testing.assert_array_equal(savings(a,'all'),[5,7,21+i,14,7+i])
        arms['current'].append(a)
        b=a.copy()
        b[0,8:12]=[2,15,4,4]
        arms['weighted'].append(b)
    out=report(arms)
    assert out['weighted_minus_current']==dict(mean=8.,interval=[8.,8.])
    c=out['marginal']['current']
    for t0,t in enumerate(TIMES):
        z=c['all'][str(t)]
        assert z['blocks']==16 and z['copies']==112 and z['net']==37+t0
        assert z['sources']==80 and z['positive']==16
        assert c['extra'][str(t)]['interval']==[1.,1.]
        assert c['first'][str(t)]['per_copy']==2.
    assert c['all']['all']['net']==38.5
    assert [c['w'+str(i)]['all']['sources'] for i in range(4)]==[64,64,128,64]
    print('single report: stratified resampling, two successive margins and identity checks ok')


if __name__=='__main__':
    main()
