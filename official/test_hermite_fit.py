import torch
import math
from hermite_fit import fit,choose,predict,BATCH
from hermite_path import FEATURES
from hermite_poly import WIDTHS,components


def synthetic(n):
    x=torch.randn(n,FEATURES)
    x[:,1]=-3.
    e=torch.randn(n,8)
    v=torch.randn_like(e)
    q=torch.eye(8)[None].expand(n,-1,-1).clone()
    w=torch.rand(n,1)+.1
    u=-e*(x[:,0:1]+.5)
    return torch.cat((x,q.flatten(1),e,u,v,w),1)


def run():
    a=synthetic(BATCH+5)
    b=synthetic(132)
    sig=torch.linspace(.25,2,8)
    h=fit(a,b,sig,len(a)*45.,epochs=2)
    r=fit(a,b,sig,len(a)*45.,epochs=2)
    assert h['selected']==r['selected'] and len(h['history'])==6
    assert all(torch.equal(v,r['state'][k]) for k,v in h['state'].items())
    f=predict(h,'cpu')
    p=h['prep']
    assert p['stats'][1,1]>0. and p['stats'][1,1]<1.e-4
    x,q,e,u,v,w=b.split((FEATURES,64,8,8,8,1),1)
    beta=f(x)
    ph,k=components(beta,q.view(-1,8,8),sig.square().reciprocal().expand_as(e),e,u,v)
    assert math.isclose(float((ph*w.flatten()).sum()),h['selected']['phi'],rel_tol=2.e-6)
    assert math.isclose(float((k*w.flatten()).sum()),h['selected']['projection'],rel_tol=2.e-6)
    opts=[dict(width=w,epoch=i,phi=4.,projection=(-1.)**i*2.,score=1.) for i in (2,1) for w in reversed(WIDTHS)]
    z=choose(opts)
    assert z['width']==z['epoch']==1
    opts[0]['score']=2.
    try:
        choose(opts)
    except AssertionError:
        return
    raise AssertionError('accepted a tampered epoch')


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.manual_seed(12317)
    run()
    print('HERMITE_FIT_OK')
