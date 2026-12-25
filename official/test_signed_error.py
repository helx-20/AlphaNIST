"""Both null, one null, nonfinite, norm underflow, and the unchanged relative tolerance."""
import torch
from single_cost import signed_error


def reject(*args):
    try:
        signed_error(*args)
    except AssertionError:
        return
    raise AssertionError('invalid signed comparison passed')


def test():
    x=torch.arange(4,dtype=torch.double)
    z=torch.zeros_like(x)
    gap=z[0]
    q=signed_error(z,z,gap,z)
    assert q['both_zero'] and q['nonzero_mass']==0 and q['full_relative']==0.
    q=signed_error(x,x,gap,x)
    assert not q['both_zero'] and q['nonzero_mass']==3 and q['reference_norm']==x.norm().item()
    assert 0.<signed_error(1.0009*x,x,gap,x)['full_relative']<.001
    for a,b in [(z,x),(x,z),(x*1.002,x),(x*1.e-300,x*1.e-300),(x*1.e300,x*1.e300)]:
        reject(a,b,gap,z)
    reject(x,x,gap+1.e-12,z)
    for f in [float('nan'),float('inf'),-float('inf')]:
        w=x.clone()
        w[-1]=f
        for a,b in [(w,x),(x,w),(w,w),(z,w),(w,z)]:
            reject(a,b,gap,x)
        reject(z,z,gap,w)
        reject(x,x,w[-1],z)


if __name__=='__main__':
    test()
    print('SIGNED_ERROR_OK')
