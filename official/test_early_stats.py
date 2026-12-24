"""Direct cost products and stratified deletion, including degenerate and invalid inputs."""
import numpy as np
import torch
from early_evidence import inspect
from test_early_evidence import make
from early_stats import AGES,RULES,METRICS,PAIRS,WIDTH,estimate,resample,deletion,vector,analyze,cohort


def test_direct():
    rng=np.random.default_rng(2365)
    d=rng.uniform(.3,2.,(4,4,32,WIDTH))
    d[...,0]+=60
    d[...,1:3]+=1500
    d[...,4+12+1]+=90
    d[:,1,:,4+12+1]-=400
    a=resample(d,100,22)
    np.testing.assert_allclose(a[0],d.mean((0,2)))
    den,num=estimate(a)
    for t,mean in enumerate(a[0]):
        arr=mean[4:].reshape(5,12)
        for j,(base,index) in enumerate([(1,1),(1,2),(2,5),(2,6),(3,9),(3,11)]):
            target=(mean[0]+arr[:,0])*(mean[base]-arr[:,index])
            no=mean[0]*mean[base]
            expected=np.r_[target-no,[target[k]-target[b] for k,b in PAIRS]]
            np.testing.assert_allclose(num[0,t,j],expected,atol=1.e-9,rtol=1.e-9)
            assert den[0,t,j]==no
    omit=deletion(d)
    for i in (0,12,36,74,95,127):
        run,loc=divmod(i,32)
        b=d.mean(2)
        b[run]=np.delete(d[run],loc,axis=1).mean(1)
        np.testing.assert_allclose(omit[i],b.mean(0))
    q=analyze(d,400,22)
    assert q['approved']==[8,24]
    assert q['critical']>1.8 and q['critical']<3.
    primary=[k for k,part in q['estimates'].items() for arm in part.values() for z in arm.values() if 'joint' in z]
    assert primary==['8','16','24']
    d[:,1,:,1]=-1.
    invalid=analyze(d,90,22)
    assert invalid['approved'] is None and invalid['estimates']['16']['raw']['ratio']['invalid']==90
    d[:]=1.
    assert analyze(d,90,22)['critical'] is None


def test_units():
    q=[inspect(*make(j,n),False) for j,n in enumerate((0,1,2,24,200,2048,3824))]
    for a in q:
        assert vector(a).shape==(WIDTH,)
    z=cohort(q)
    assert z['openings']==7*3840
    assert z['rules']['ratio']['n']==2+1+4*24
    assert sum(v['n'] for v in z['reference'])==7*128
    assert cohort(q[:1])['union']==0


if __name__=='__main__':
    torch.set_num_threads(2)
    test_direct()
    test_units()
    print('Cost products, paired contrasts, 3 primary tests, invalid/zero cases and run-stratified deletion OK')
