"""Group count variance incorporates the fact that devices choose a common index."""
import numpy as np
from packet_tracker import bins


def test():
    k=8
    z=np.arange(k*2*3*2,dtype=float).reshape(k,2,3,2)+1
    pick=np.arange(k)%4
    counts=np.zeros((k,2,4,2,5),np.int64)
    for r in range(2):
        y=np.arange(4) if not r else np.arange(3,-1,-1)
        counts[:,r,:,1,0]=y
        counts[:,r,:,0,0]=4096*32-y
    parts=bins(z,counts,pick,4)
    for j,t in enumerate(parts):
        assert t['candidates']==48 and t['group_sd']==0 and t['group_mean']==3
        assert t['balance_wins']==[[0,0],[0,0]] and t['realized_sq']==0
        expect=np.sum(z[j*4:j*4+4],(0,1))
        np.testing.assert_allclose(t['ratios'],expect[2]/expect[:2])
    z[:,:,:]=z[:,:,::-1].copy()
    counts[:,1]=counts[:,0]
    a,=bins(z,counts,pick,8)
    assert a['balance_wins']==[[16,16],[16,16]] and np.isclose(a['group_sd']**2,5)
    assert a['realized']==0 and a['realized_sq']==40
    assert a['selected'][1]==[24,0,0,0,0]
    print('packet card alignment and relative residuals OK')


if __name__=='__main__':
    test()
