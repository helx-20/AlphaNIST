import itertools
from pathlib import Path
import torch
from action_match import dif,link,material


def check():
    src=Path(__file__).with_name('action_probe.py').read_bytes()
    material(src)
    try: material(src+b' ')
    except AssertionError: pass
    else: raise RuntimeError('unpinned')
    x=torch.tensor([[[0,1],[1,2],[3,5]]])
    assert dif(x).tolist()==[[1,4,3]]
    ix=torch.tensor([[1,3,0],[7,8,4]])
    torch.manual_seed(73)
    mu,sd,e=torch.randn(10,8),torch.rand(10,8),torch.randn(10,8)
    for mask in itertools.product((True,False),repeat=4):
        active,shared=torch.tensor(mask[:2]),torch.tensor(mask[2:])
        expected=mu+sd*e
        for i,(a,b,c) in enumerate(ix.tolist()):
            if active[i]:
                for d in (b,c):
                    expected[d]=mu[d]+sd[d]*e[a] if shared[i] else expected[a]
        assert torch.equal(link(mu,sd,e,ix,active,shared),expected)
    print('matched controls, released lanes and pin ok')


if __name__=='__main__':
    check()
