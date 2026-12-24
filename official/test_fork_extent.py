"""Enumerate all without-replacement samples and compare to known finite-population totals."""
from itertools import combinations
import numpy as np
from fork_range import assign
from fork_extent import estimate,delta


def test_cut():
    for n in (0,1,23,24,25,48,63,97,225):
        ids=np.arange(n)[::-1]
        x=ids.astype(float)
        labels,given,tie=assign(ids,x,x,x)
        assert given.sum()==min(24,n) and not tie.any()
        labels2,given2,tie=assign(ids,x*0,x*0,x*0)
        assert labels2.tolist()==labels[::-1].tolist()
        assert given2.sum()==(n if n<=24 else 0)
        assert list(tie)==[n>q for q in (24,48,96,192,24,24)]
    x=np.arange(31.,0.,-1)
    x[22:26]=9.
    l,s,t=assign(np.arange(len(x)),x,x,x)
    assert s.sum()==22 and t[0] and t[-1] and t[-2]
    l,s,t=assign(np.arange(len(x)),x,-x,x)
    assert s.all()


def test_unbiased():
    rng=np.random.default_rng(766619)
    for n,k in [(3,2),(3,3),(5,2),(6,4),(7,3)]:
        records=[]
        truth=[]
        for _ in range(2):
            labels=np.arange(n)%3
            known=np.arange(n)%4==1
            y=rng.normal(size=(n,2))
            y[:,0]=np.abs(y[:,0])+1.
            pred=np.square(rng.normal(size=(n,2)))
            totals=np.zeros((3,3))
            np.add.at(totals[:,:2],labels,y)
            truth.append(totals)
            values=[]
            for draw in combinations(range(n),k):
                use=np.isin(np.arange(n),draw)
                x=estimate(labels,np.where((use|known)[:,None],y,np.nan),known,use,pred,3)
                values.append(x)
            records.append(np.stack(values))
            for q in range(2):
                z=records[-1][:,q]
                np.testing.assert_allclose(z.mean(0)[:,:2],totals[:,:2],atol=2.e-12)
                u=z[:,:,:2].cumsum(1)
                d=u-u.mean(0)
                np.testing.assert_allclose(z.mean(0)[:,2],(d[:,:,0]*d[:,:,1]).mean(0),atol=2.e-12)
        design=(records[0][:,None]+records[1][None,:])/2
        net=delta(9.,8.,design,2,n)
        want=delta(9.,8.,np.mean(truth,axis=0),2,n)
        for q in range(2):
            np.testing.assert_allclose(net[:,:,q].mean((0,1))[:,:2],want[:,:2],atol=2.e-12)
        if n==k:
            assert (net[...,3]==0).all()
        else:
            assert np.max(np.abs(net[:,:,0].mean((0,1))[:,2]-want[:,2]))>1.e-9


if __name__=='__main__':
    test_cut()
    test_unbiased()
    print('Tie boundaries and full enumeration of two independent panels correct')
