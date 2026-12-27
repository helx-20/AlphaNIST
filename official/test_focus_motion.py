"""Check the analytic clip, direction and scale decomposition by independent calculations."""
import torch
from guard import limits
from focus_motion import clipped,projection,measure


def test():
    torch.set_num_threads(2)
    torch.manual_seed(1)
    torch.set_default_dtype(torch.double)
    y=torch.randn(20,8)*3.
    s=.25+torch.rand(8)
    z=torch.randn_like(y)/50
    b=torch.distributions.Normal(0.,1.)
    q=b.icdf((torch.arange(20000)+.5)/20000)
    truth=(y[:,:7,None]+s[:7,None]*q).clamp(-limits('cpu',.9)[:,None],limits('cpu',.9)[:,None]).mean(2)
    torch.testing.assert_close(truth,clipped(y,s)[0],atol=1.e-5,rtol=0)
    assert projection(z*3,z)['orthogonal']<1.e-12
    r=measure((y,s),(y+s*z,s),z,torch.arange(20)%5)
    for v in r:
        for k in ('all8','arm7','executed7'):
            assert abs(v[k]['coefficient']-1)<1.e-10 and v[k]['orthogonal']<1.e-10
    t=1+s
    r=measure((y,s),(y+s*z,t),z,torch.arange(20)%5)[0]
    a=torch.distributions.Normal(y+s*z,t)
    b=torch.distributions.Normal(y,s)
    assert abs(torch.distributions.kl_divergence(a,b).sum(1).mean()-r['mean_kl']-r['scale_kl'])<1.e-11
    print('PASS joint cap integral, projection, KL to start')


if __name__=='__main__':
    test()
