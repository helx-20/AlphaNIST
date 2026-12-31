"""Exact projections and Gaussian comparisons on isolated, opposing and interacting replacements."""
import torch
from itertools import product
from pick_buffers import vectors,profile,gap,by_group


def main():
    torch.set_num_threads(2)
    torch.manual_seed(318031)
    a,b,c,d,e,f=[torch.randn(71,8,dtype=torch.double) for _ in range(6)]
    v=1.+torch.rand(8,dtype=torch.double)
    cube={(i,j,k):a+i*b+j*c+k*d+i*j*e+i*j*k*f for i,j,k in product(range(2),repeat=3)}
    parts=vectors(cube)
    for k,o in zip(('network','statistics','noise'),(b+e/2+f/3,c+e/2+f/3,d+f/3),strict=True):
        torch.testing.assert_close(parts[k],o,rtol=1.e-12,atol=1.e-12)
    for x in profile(parts,v).values():
        assert abs(sum(x['projection'].values())-1)<1e-12
    states={(i,j):a+(2*i-j)*b for i,j in product(range(2),repeat=2)}
    simple=profile(vectors(states),v)
    for x in simple.values():
        assert abs(x['projection']['statistics']+1)<1.e-12
        assert abs(x['projection']['network']-2)<1.e-12
    equal={(i,j):a for i,j in states}
    flat=by_group(equal,[v,v],v,v[:7])
    for k in ('pre','post'):
        assert flat[k]['all']['rms']['total']==0 and flat[k]['all']['projection']['statistics'] is None
    d1=torch.distributions.Normal(a,v)
    d2=torch.distributions.Normal(b,v)
    expect=torch.distributions.kl_divergence(d1,d2).mean(0)
    obs=gap(a,b,v)
    torch.testing.assert_close(expect,torch.tensor(obs['per_axis'],dtype=torch.double),rtol=1.e-12,atol=1.e-12)
    assert abs(obs['avg']-float(expect.sum()))<1.e-12
    assert abs(obs['rms4']**2-2*obs['per_axis'][3])<1.e-12
    print('two and three terms including interaction, cancellation, zero denominator and Gaussian cost verified')


if __name__=='__main__':
    main()
