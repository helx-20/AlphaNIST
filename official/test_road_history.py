"""Cross-check phase boundaries and a noisy linear trend with independent least squares."""
import numpy as np
from road_history import address,AGES,ORDER,effects,analyze


def test():
    assert len({address(k,m)[1] for k in AGES for m in ORDER})==80
    for k,prefix,classifier in [(85,'force','w88forceback'),(92,'force','w92forcestay'),
                                 (93,'gap','j96forcestay'),(95,'gap','j96forcestay'),
                                 (96,'far','j96forcestay'),(100,'far','j100forcestay')]:
        assert address(k,'CR')==(prefix+f'Point{k}.json',classifier+str(k))
    rng=np.random.default_rng(915)
    for ages,methods in ((AGES[:12],ORDER[:4]),(AGES,ORDER[:4]),(AGES,ORDER)):
        shape=(5,5,128,len(ages),len(methods))
        sample=rng.integers(0,3,shape)
        slots=rng.integers(0,75,shape[:3])
        y=analyze(sample,slots,ages,methods,100)
        assert y['family']==len(methods)*3
        count=(sample==0).sum((0,1,2))
        for i,m in enumerate(methods):
            v=count[:,i]
            y1=np.array([np.polyfit(np.delete(ages,j),np.delete(v,j),1)[0] for j in range(len(ages))])
            np.testing.assert_allclose(y1,np.array(y['slope_cases_without'])[:,i],atol=1.e-11)
            for key,val in [('slope',np.polyfit(ages,v,1)[0]),('gain',v[-4:].mean()-v[:4].mean()),
                            ('recent',v[-4:].mean()-v[-8:-4].mean())]:
                np.testing.assert_allclose(y['items'][m+'_'+key]['pp'],100*val/slots.size,atol=1.e-12)


if __name__=='__main__':
    test()
    print('80 model names, 39 contrasts and 192 one-checkpoint deletions passed')
