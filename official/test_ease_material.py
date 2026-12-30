"""The startup world coefficients, including torsional and rolling friction, must all match."""
import torch
from ease_check import verify_material,LANES


def test():
    x=torch.tensor([[u,.005,.0001] for u in [.5]+[1.]*8+[.75]*5],dtype=torch.float32).repeat(LANES,1,1)
    verify_material(x)
    rejects=0
    for axis in range(3):
        for who in (0,LANES-1,slice(None)):
            z=x.clone()
            z[who,-1,axis]+=.001
            try:
                verify_material(z)
            except AssertionError:
                rejects+=1
            else:
                raise AssertionError(who)
    assert rejects==9
    print('nine material changes rejected')


if __name__=='__main__':
    test()
