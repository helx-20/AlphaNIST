"""Direct cost products and paired identities for the two possible arm sets."""
import torch
import numpy as np
from test_sequence_evidence import unit
from sequence_stats import aggregate,summarize,pairs,name,product
from sequence_evidence import vector,PLANS


def test(early):
    d=unit(early)
    z=aggregate([d,d,d],early)
    np.testing.assert_allclose(z['mean'],vector(d))
    m=d['use'].shape[1]
    rng=np.random.default_rng(519+early)
    data=rng.uniform(.85,1.15,(3,128,3+3*m))
    data[...,:3]*=np.array([60.,5000.,3.e9])
    for i in range(m):
        data[...,3+3*i:6+3*i]*=[1.,110.*(i+1),8.e7*(i+1)]
    data[...,3+3*(m-1)+2]*=.01
    s=summarize(data,400)
    assert s['scales']['raw']['passed']==list(PLANS[1:m])
    assert s['scales']['adam']['worse']==[PLANS[m-1]]
    assert s['viable']==list(PLANS[1:m-1])
    mean=data.mean((0,1))
    check=product(data)
    base,nom=product(mean)
    assert check[1].shape==(3,128,2,len(pairs(m)))
    assert base.shape==(2,) and nom.shape==(2,s['family'])
    for k,metric in enumerate(('raw','adam')):
        c=mean[0]
        v=mean[1+k]
        val={(i):(c+a[0])*(v-a[k+1])/(c*v) for i,a in enumerate(mean[3:].reshape(m,3))}
        val[-1]=1.
        for l,(i,j) in enumerate(pairs(m)):
            q=s['scales'][metric]['differences'][name(i,j)]
            truth=val[i]-val[j]
            np.testing.assert_allclose(q['value'],truth,atol=1.e-13)
            np.testing.assert_allclose(nom[k,l]/base[k],truth,atol=1.e-13)
            for h,t in ((0,0),(1,65),(2,127)):
                b=data.mean(1)
                b[h]=np.delete(data[h],t,0).mean(0)
                cn,un=product(b.mean(0))
                assert q['deletion'][0]-1.e-12<=un[k,l]/cn[k]<=q['deletion'][1]+1.e-12
    data[:,:,2]=-1.
    assert summarize(data,100)['viable'] is None
    data[:]=1.
    assert summarize(data,100)['viable'] is None


if __name__=='__main__':
    torch.set_num_threads(2)
    for e in (0,24):
        test(e)
    print('Scalar products, arm sets, joint pass and veto, lossless movement/task/age attribution and deletion OK')
