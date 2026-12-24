"""Synthetic slots test arithmetic only. The five-bank suite is unchanged."""
import numpy as np
from explore_effect import analyze
from test_explore_condition import reject


def test():
    slots=np.broadcast_to(np.array([3,3,5,5,5,7]),(5,5,6))
    data=np.zeros((3,2,3,*slots.shape),dtype=np.uint8)
    data[:,0,0,:,:,0]=1
    data[2,1,0,:,:,1:3]=2
    data[1,1,1,:,:,3]=2
    data[0,0,2,:,:,0]=1
    d=analyze(data,slots,100)
    x=d['stats']
    assert len(x)==12 and d['exploratory']
    assert x['flatplain_last_142']['clean']['net']==25
    assert x['flatplain_last_144']['clean']['net']==50
    assert x['flatplain_last_both']['clean']['net']==37.5
    assert x['flatplain_last_both']['safety']['net']==-12.5
    assert x['flatplain_last_both']['timeout']['net']==-25
    assert x['flowplain_last_both']['clean']['net']==0
    assert abs(x['flatplain_mean_both']['clean']['net']-100/6)<1e-9
    assert abs(x['flowplain_mean_both']['clean']['net'])<1e-9
    assert x['flowplain_mean_142']['clean']['net']<0
    assert x['flowplain_mean_144']['clean']['net']>0
    reject(analyze,data[:2],slots,100)
    data[0,0,0,0,0,0]=3
    reject(analyze,data,slots,100)


if __name__=='__main__':
    test()
    print('Three-arm exploratory effects, stage averages, cause partition and rejection checks passed')
