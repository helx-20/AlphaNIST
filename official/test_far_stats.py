import numpy as np
from far_stats import analyze,contrast,AGES,SEED,NAMES


def test():
    rng=np.random.default_rng(8115)
    slots=rng.integers(0,21,size=(5,5,65))
    y=rng.integers(0,6,size=(9,*slots.shape,5),dtype=np.int8)
    result=analyze(y,slots,False,200)
    assert result['family']==16 and result['seed']==105100
    # Compute from marginal success and contact counts, independently of paired design.
    for a,v in zip(AGES,y,strict=True):
        p,m,r,c,s=(v==0).sum((0,1,2))
        _,fm,fr,fc,fs=((v==1)|(v==2)|(v==3)).sum((0,1,2))
        assert result['changes'][a]==[s-r,s-p,c-m,c-p,s-c,s-c-r+m,fr-fs,fm-fc]
    z=y.copy()
    z[4]=0
    assert result['items']==analyze(z,slots,False,200)['items']
    alt=analyze(y[-1:],slots,True,200)
    assert alt['family']==8 and alt['seed']==105101 and alt['gate'] is None
    for k,v in zip(NAMES,result['changes'][100],strict=True):
        assert abs(alt['items'][k]['pp']-100*v/slots.size)<1e-12
    two=np.zeros_like(y)
    two[...,1]=two[...,4]=2
    assert (contrast(two)[...,5]==-2).all()
    assert (contrast(two)[...,7]==1).all()
    print('Matched 8 and 16 contrasts, stage omission, both signs and magnitude-two interactions')


if __name__=='__main__':
    test()
