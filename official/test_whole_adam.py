"""Independent optimizer, bias correction, clipping, shape and offset tests."""
import sys
import torch
import numpy as np
from pathlib import Path
from whole_adam import Adam,extract,transformed_gram,POLICY
from freeze_report import sha


def direct(a,x):
    p=-a.lr/(1-a.b1**(a.step+1))
    d=1-a.b2**(a.step+1)
    def step(y,linear):
        z=torch.zeros_like(y) if linear else y.square()
        return p*(a.b1*a.m+(1-a.b1)*y)/(((a.b2*a.v+(1-a.b2)*z)/d).sqrt()+a.eps)
    return tuple(step(x,l)-step(torch.zeros_like(x),l) for l in (False,True))


def test():
    torch.manual_seed(71618)
    d=27
    m=torch.randn(d,dtype=torch.double)*.02
    v=torch.rand_like(m)*1.e-3
    m[:3]=0.
    v[:3]=0.
    a=Adam(m,v,.0001,4,('layer','other'),((3,7),(6,)),.89,.97,1.e-7)
    for fac in (1.e-4,1.):
        z=torch.randn(4,9,d)*fac
        z[:,:,:1]=0.
        z[0,0]=0.
        r,n=transformed_gram(z,a,width=5)
        x=z.flatten(0,1).double()
        h=x.norm(dim=1,keepdim=True)
        np.testing.assert_allclose(np.ravel(n),h.flatten().numpy())
        g=x/(h+1.e-6).clamp(min=1.)
        v0,v1=direct(a,g)
        raw,_=direct(a,x)
        for label,u in [('clipped',v0),('linear',v1),('unclipped',raw)]:
            np.testing.assert_allclose(r[label].reshape(36,36),u@u.T,rtol=1.e-10,atol=1.e-17)
        for flag in (True,False):
            assert max(a.reference(x[2],flag).values())<5.e-15
        assert np.array_equal(r['clipped'],r['unclipped'])==(fac<.01)
    x=torch.randn_like(m)
    assert (a.transform(x,0,len(m))[0]-a.transform(x,0,len(m))[1]).abs().max()>1.e-7
    print('Adam zero step, old momentum, bias correction, linear denominator and clipped strided Gram OK')


if __name__=='__main__':
    torch.set_num_threads(3)
    test()
    if len(sys.argv)>1:
        f=Path(sys.argv[1])
        assert sha(f)==POLICY
        state=extract(torch.load(f,weights_only=True,map_location='cpu'))
        g=torch.randn_like(state.m)*.002
        for clip in (False,True):
            e=state.reference(g,clip)
            print('actual 72k moments',len(e),clip,max(e.values()))
