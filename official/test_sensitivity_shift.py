"""Check causal radius accounting, trajectory likelihood signs and the two-host family."""
import numpy as np
from sensitivity_shift import AMOUNTS,POLICY,offset,record
from sensitivity_shift_stats import compute,metrics,vector


def check(seed):
    rng=np.random.default_rng(seed)
    length=np.array([1,2,16,17,349,350,8,63])
    n=length.sum()
    b=rng.normal(size=(n,8))*.00015
    b[0]=0.
    b[3:19]*=100.
    b[19:36]*=5.
    b[-63:]*=4.
    e=rng.normal(size=b.shape)
    v,total=offset(b,length)
    expected=[]
    i=0
    for j,m in enumerate(length):
        used=0.
        for row in b[i:i+m]:
            z=row*64.
            target=min(np.linalg.norm(z),.125,np.sqrt(max(.25-used,0.)))
            expect=z*target/max(np.linalg.norm(z),1.e-100)
            expected.append(expect)
            used+=expect@expect
        np.testing.assert_allclose(total[j],used,atol=1.e-13)
        i+=m
    np.testing.assert_allclose(expected,v,atol=1.e-12)
    assert total[0]==0 and np.isclose(total[2],.25)
    f=np.array([0,1,1,0,0,1,0,1])
    pred=rng.random(n)
    features=rng.normal(size=(n,3))*.002
    val=record(length,f,pred,b,features,e)
    result=(pred-np.repeat(f,length))**2
    net=result-(pred-np.repeat(f,length)-features.sum(1))**2
    np.testing.assert_allclose(sum(val['gain'])+val['cross'],net.sum(),atol=1.e-12)
    start=length.cumsum()-length
    for x,a in zip(val['data'],AMOUNTS,strict=True):
        log_step=((e**2-(e-a*v)**2)*.5).sum(1)
        weights=np.exp(np.add.reduceat(log_step,start))
        np.testing.assert_allclose([x['delta'],x['shift'],x['second'],x['wf'],x['maximum']],
                                   [(1.-weights)@f,(weights-1.).sum(),weights@weights,weights@f,weights.max()],
                                   rtol=1.e-11,atol=1.e-12)
        np.testing.assert_allclose(x['top'],np.sort(weights[f.astype(bool)]),atol=1.e-12)
    return vector(val)


def test():
    rows=np.stack([check(i) for i in range(24)])
    q=metrics(rows)
    np.testing.assert_allclose(q[:,:3],rows[:,2:5]/8.)
    np.testing.assert_allclose(q[:,3:6],rows[:,5:8]/2.)
    np.testing.assert_allclose(q[:,6:],rows[:,8:]/8.)
    inputs=dict(zip(POLICY,np.split(rows,2)))
    r=compute(inputs,400)
    assert r['valid']==28 and r['critical']>1.
    for key,values in inputs.items():
        point=metrics(values.sum(0,keepdims=True))[0]
        np.testing.assert_allclose([v['estimate'] for v in r['terms'][key].values()],point)
    print('PASS 24 mixed-length panels, causal offsets, likelihood, 28 paired estimates')


if __name__=='__main__':
    test()
