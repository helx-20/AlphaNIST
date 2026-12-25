"""CPU checks include a leakage counterexample, linear equivalence and a known finite population."""
import numpy as np
import torch
from fork_head import fit_xy, predict_xy
from depth_data import first
from refit_head import fields, PRICE
from depth_fit import choose, initialize, select, KINDS
from depth_stats import share, totals, contrasts, net_step


def synthetic():
    torch.manual_seed(145)
    net={'mu':torch.zeros(294),'sd':torch.ones(294)}
    for j,n,m in ((0,294,256),(2,256,256),(4,256,3)):
        net[f'layers.{j}.weight']=torch.randn(m,n)/np.sqrt(n)
        net[f'layers.{j}.bias']=torch.randn(m)*.04
    inputs=torch.randn(2304,294)
    x=first(net,inputs)
    y=torch.rand(len(x),2,dtype=torch.double)*10+3
    y[::14,0]=-1.
    u=fields(net,inputs,torch.rand(len(x)),torch.randint(8,129,(len(x),)))
    return net,u,x,y


def test_models():
    net,u,x,y=synthetic()
    stop=torch.arange(len(y))%4==3
    p=fit_xy(u,y)
    changed=y.clone()
    changed[stop,0]*=100.
    for kind in KINDS:
        m=initialize(net,p,kind)
        torch.testing.assert_close(m.features(u,x),u.float(),rtol=2.e-5,atol=1.e-6)
        torch.testing.assert_close(m.predict(u,x),predict_xy(p,u),rtol=2.e-5,atol=1.e-5)
        assert m.trunk.weight.requires_grad==(kind=='adapt')
        a=choose(net,kind,u,x,y,stop,1)
        b=choose(net,kind,u,x,changed,stop,1)
        for k in ('linear','start','final','initial'):
            assert a[k]==b[k]
        assert [z['train'] for z in a['curve']]==[z['train'] for z in b['curve']]
        assert a['curve'][1]['validation']!=b['curve'][1]['validation']
    assert select([dict(validation=[1,1]),dict(validation=[0,2])])==0


def test_estimation():
    # Average all cyclic samples of 24 distinct rows, including many zero-hit samples.
    s=np.r_[np.arange(80.),np.ones(23)*80.]
    n=len(s)
    g=np.arange(n)**2+1.
    d=np.arange(n)+3.
    prob,_=share(s,.1)
    assert not prob[:80].any()
    np.testing.assert_allclose(prob[80:],.1*n/23)
    sums=[]
    for j in range(n):
        ix=np.roll(np.arange(n),j)
        z=totals(s[ix],g[ix[:24]],d[ix[:24]],.1)
        sums.append(z)
    assert any(z[4] for z in sums)
    expected=[prob@(g-PRICE*d)/(.1*n), (prob@g)/(prob@d)]
    np.testing.assert_allclose(net_step(np.sum(sums,0)),expected,rtol=1.e-12)
    for frac in (.05,.1,.2):
        np.testing.assert_allclose(share(np.zeros(313),frac)[0],frac)
    p=np.array([[1.,3.],[4.,1.],[7.,6.]])
    np.testing.assert_array_equal(contrasts(p,False),[[3.,-2.],[6.,3.],[3.,5.]])


if __name__=='__main__':
    torch.set_num_threads(2)
    test_models()
    test_estimation()
    print('depth tests passed')
