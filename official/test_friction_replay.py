"""Exhaust the 64-cell assignment, inverse order and return control. No simulator needed."""
import torch
from friction_replay import positions,choose,use,ROOT,UNIT,ITEMS


def check():
    x=torch.arange(320).reshape(20,8,2).float()
    states=torch.randn(160,72,generator=torch.Generator().manual_seed(940))
    assert tuple(ROOT)==(0,31,45,59) and UNIT==131072
    for phase,n in [('pilot',20),('formal',132)]:
        a,b=choose(phase)
        assert len(a)*len(b)==n
    assert len(ITEMS)==22 and list(choose('formal')[1])==[21,*range(21)]
    for m in range(22):
        mat=use(x,m)
        s=positions(torch,states,m)
        for lane in range(8):
            if m<16:
                assert torch.equal(mat[:,lane],x[:,(lane+(m if m<8 else 15-m))%8])
            elif m in (20,21):
                assert (mat==.75).all()
            else:
                assert (mat==(.4,.7,1.,.7)[m-16]).all()
        if m!=19:
            assert torch.equal(s,states)
        else:
            r=states.clone()
            for i in ROOT:
                y=s[:,i:i+3]
                assert torch.equal(y,(y.double()*UNIT).round()/UNIT)
                assert (y-r[:,i:i+3]).abs().max()<=.5/UNIT
                for o in (-52.,-7.,0.,19.,52.):
                    assert torch.equal((y+o).double()-o,y.double())
                r[:,i:i+3]=y
            assert torch.equal(s,r)
    print('friction crossing, rewind and grid OK')


if __name__=='__main__':
    check()
