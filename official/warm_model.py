"""Trainable SimBa value backbone on frozen inputs, optionally conditioned on age."""
from pathlib import Path

import torch

from warm_replay import BASE,HORIZON,WIDTH,digest


KNOTS=(0,128,224,256,288,320,336,344)
ADJUST='failure_adjustment'


def basis(age):
    """Continuous hinges encoding completed actions only. No outcome information."""
    age=age.float().reshape(-1,1)
    knots=age.new_tensor(KNOTS)
    return 4.*((age-knots)/(HORIZON-knots)).clamp_min(0.)


def inputs(x,age,clock):
    assert x.ndim==2 and x.shape==(age.numel(),WIDTH)
    return torch.cat([x,basis(age)],1) if clock else x


def source(path):
    model=Path(path).resolve(strict=True)
    assert model.name=='model_53000.pt' and digest(model)==BASE
    d=torch.load(model,map_location='cpu',weights_only=False)
    assert d['iter']==53000
    return d['critic_state_dict']


def network(state,clock,*,zero=True):
    from isaaclab_tasks.contrib.nist.config.agents.models import SimBaNetwork
    with torch.random.fork_rng(devices=[]),torch.device('cpu'):
        net=SimBaNetwork(WIDTH+len(KNOTS)*clock,1,hidden_dim=256,activation='swish')
    values={k[4:]:v for k,v in state.items() if k.startswith('mlp.')}
    if clock and values['0.weight'].shape[1]==WIDTH:
        values['0.weight']=torch.nn.functional.pad(values['0.weight'],(0,len(KNOTS)))
    net.load_state_dict(values,strict=True)
    if zero:
        with torch.no_grad():
            net[-1].weight.zero_()
            net[-1].bias.zero_()
    return net


def combine(base,net,clock):
    new={k:v.clone() for k,v in base.items() if not k.startswith('mlp.')}
    new.update({'mlp.'+k:v.detach().cpu().clone() for k,v in net.state_dict().items()})
    validate(base,new,clock)
    return new


def validate(base,new,clock):
    if ADJUST in new:
        assert clock and ADJUST not in base and new[ADJUST].shape==(HORIZON,)
        assert new[ADJUST].dtype==torch.float32 and new[ADJUST].isfinite().all()
    assert new.keys()-{ADJUST}==base.keys()
    for name,v in new.items():
        if name==ADJUST:
            continue
        assert torch.isfinite(v).all() and v.dtype==base[name].dtype
        if name=='mlp.0.weight' and clock:
            assert base[name].shape==(256,WIDTH) and v.shape==(256,WIDTH+len(KNOTS))
        else:
            assert v.shape==base[name].shape
        if not name.startswith('mlp.'):
            assert torch.equal(v.cpu(),base[name].cpu())
