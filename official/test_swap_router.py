"""Check both cross directions against unmodified Gaussian outputs."""
import torch
from torch import nn
from pathlib import Path
import sys
import bridge_rules
import swap_router
from test_bridge_gate import Actor,reject
from swap_router import cross,location,authorize,CARDS,ARMS,CODES,TEST
from high_router import act
from swap_bind import files


def test(root):
    here=Path(__file__).parent
    for f,s in files(Path(bridge_rules.__file__).parent).items():
        assert (here/f).read_text()==s
    n=512
    x=torch.randn(n,8)
    a,b=Actor(.7),Actor(1.2)
    a.register_buffer('mean',torch.ones(8))
    b.register_buffer('mean',torch.zeros(8))
    src=[y.distribution.std_param.clone()*.4 for y in (a,b)]
    u=cross(a,b)
    assert u==[p.tolist() for p in src[::-1]]
    with torch.no_grad():
        for f in (False,True):
            mask=torch.full((n,),f)
            state=torch.get_rng_state()
            y=act(a,b,x,mask,verify=True)
            torch.set_rng_state(state)
            mu=(b if f else a)(x)
            goal=torch.distributions.Normal(mu,src[1-int(f)]).sample()
            assert torch.equal(y,goal)
    assert cross(a,b)==[p.tolist() for p in src]
    reject(cross,a,a)
    for v in ARMS:
        for code in CODES:
            for seed,card in zip(TEST,CARDS,strict=True):
                name=v+'114'
                out=location(root,name,code,seed,card)
                assert out.name==str(seed)+card
                if v=='fnhb':
                    f,h,d=authorize(root,name,code,seed,card)
                    assert f==out and h==(-1 if code=='mean' else 1)
                    assert d['mean_from']!=d['scale_from']
                reject(location,root,name,'high',seed,card)
                reject(location,root,name,code,seed,'h1')
                reject(location,root,name,code,2458000,card)
                reject(location,root,v+'115',code,seed,card)
                if v.endswith('z'):reject(location,root,v+'120',code,seed,card)
    print('SWAP_GAUSSIAN_OK')


if __name__=='__main__':test(Path(sys.argv[1]))
