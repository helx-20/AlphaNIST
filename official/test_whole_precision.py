"""Numerical identity, additive error, within-card centering, no-effect case."""
import numpy as np
import torch
from whole_precision import measure,summarize


def tests():
    torch.manual_seed(72681)
    x=torch.randint(-40,40,(2,11,3,15)).float()
    x[1]+=200
    dx=x[:,:,1:]-x[:,:,:1]
    dx[0,0,1,1]-=2.
    vv=[]
    ee=[]
    for i in range(2):
        v,e=measure(zip(x[i],dx[i]))
        full=torch.cat([x[i],x[i,:,[0]]+dx[i]],dim=1).double()
        np.testing.assert_allclose(v,full.var(dim=0).sum(dim=1).numpy(),rtol=1.e-12)
        assert e.shape==(11,2,3) and np.max(e[:,0,0])==0.
        if i==0:
            np.testing.assert_allclose(e[0,1,0],2./x[i,0,2].double().norm().item())
        else:
            assert np.max(e[:,:,0])==0.
        vv.append(v)
        ee.append(e)
    vv=np.stack(vv)
    ee=np.concatenate(ee)
    p=summarize(vv,ee)
    assert p['fixed']['gap']==0 and p['updated']['gap']!=0.
    assert abs(p['updated']['per_pair_gap'][1])<1.e-14
    assert np.isclose(p['updated']['gap'],(vv[0,4]-vv[0,2])/vv[:,0].sum())
    nochange=x[0,:,:1].expand(-1,3,-1)
    v,e=measure(zip(nochange,torch.zeros_like(dx[0])))
    assert (v==v[0]).all() and (e==0.).all()
    try:
        measure(zip(nochange[:1],dx[0,:1]))
    except AssertionError:
        pass
    else:
        raise AssertionError("single batch accepted")
    print('direct identity, perturbation, card strata and zero change passed')


if __name__=='__main__':
    tests()
