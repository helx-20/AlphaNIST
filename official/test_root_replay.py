"""Exhaust all position-only changes on stored starts and one set of synthetic coordinates."""
import sys,torch
from pathlib import Path
from root_replay import positions,ROOT,UNIT,ITEMS,DESIGN,digest


def test(x):
    assert torch.isfinite(x).all()
    keep=[j for j in range(72) if all(j-k not in (0,1,2) for k in ROOT)]
    ix=[j+k for j in ROOT for k in range(3)]
    grid=positions(torch,x,3)[:,ix]
    assert (grid-x[:,ix]).abs().max()<=.5/UNIT
    for i,t in enumerate(ITEMS):
        y=positions(torch,x,i)
        assert torch.equal(x[:,keep],y[:,keep])
        if i in (0,9):
            assert torch.equal(x,y)
        elif i in (1,2):
            changed=slice(None,3) if i==1 else slice(3,None)
            fixed=slice(3,None) if i==1 else slice(None,3)
            assert torch.equal(y[:,ix][:,changed],grid[:,changed])
            assert torch.equal(y[:,ix][:,fixed],x[:,ix][:,fixed])
        else:
            diff=(y[:,ix].double()-grid.double()).reshape(-1,4,3)
            assert (diff==diff[:,:1]).all()
            by_axis=(diff[0,0]*UNIT).tolist()
            assert by_axis=={3:[0,0,0],4:[-1,0,0],5:[1,0,0],6:[0,-1,0],7:[0,1,0],8:[0,0,0]}[i]


if __name__=='__main__':
    torch.manual_seed(120476)
    test(torch.randn(1024,72))
    f=Path(sys.argv[1])/'case120switch'/'designa.pt'
    assert digest(f)==DESIGN
    d=torch.load(f,map_location='cpu',weights_only=True)
    test(d['states'][0])
    print('All 10 poses checked for 64 stored commands and 1,024 synthetic cases')
