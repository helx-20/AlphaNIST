from expand_stats import draw,analyze,costs,KEYS
from expand_report import summary,SCHEMA
import numpy as np


def test_strata():
    rng=np.random.default_rng(8173)
    a=rng.random((2,4,32,12))+.1
    a[...,0]*=90
    a[...,1:3]*=1.e5
    a[...,3:6]=np.cumsum(a[...,3:6],axis=-1)
    a[...,6:]*=1500
    a[...,2]*=1.e11
    a[...,9:]*=1.e11
    a[...,0]+=np.arange(2)[:,None,None]*12+np.arange(4)[None,:,None]*4
    avg,b=draw(a,71,1280)
    key=np.random.default_rng(1280).integers(0,32,(71,2,4,32))
    exp=np.stack([np.stack([np.mean([a[j,t,row[j,t]].mean(0) for j in (0,1)],0) for t in range(4)]) for row in key])
    np.testing.assert_allclose(exp,b[:,:4])
    np.testing.assert_allclose(b[:,-1],exp.mean(1))
    den,num=costs(b)
    for j in range(2):
        c=b[...,:1]
        v=b[...,1+j:2+j]
        d=b[...,3:6]
        g=b[...,6+3*j:9+3*j]
        direct=(c+d)*(v-g)/(c*v)-1.
        z=(num/den)[:,:,j]
        np.testing.assert_allclose(z[:,:,:3],direct,atol=1.e-14)
        np.testing.assert_allclose(z[:,:,3:],np.diff(direct),atol=1.e-14)
    out=analyze(a,reps=212)
    assert out['defined'] and out['critical_two']<=out['critical_all']
    assert sum('primary' in z for s in out['rows'].values() for q in s.values() for z in q.values())==2
    a[...,2]=-1
    assert not analyze(a,51)['defined']


def test_counts():
    row=np.array([[0,4,1.,4.,2,1,1],[1,2,-1.,1.,1,1,0],[2,3,6,8.,0,0,0]])
    desc=summary([[row,row[:1],row[:0]]]*3)
    assert [desc[k]['n'] for k in SCHEMA]==[9,3,0]
    assert desc[SCHEMA[0]]['raw']==18.
    assert desc[SCHEMA[0]]['failure_count'][2]['safety']==3


if __name__=='__main__':
    test_strata()
    test_counts()
    print('2x4 strata, all 50 contrasts, two primary intervals, unsupported denominator, endpoint groups OK')
