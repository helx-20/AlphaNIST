"""Compute the sealed action signal from currently observable inputs, before any outcome."""
from pathlib import Path
import torch

BUNDLE='773e62f7a01fad1bb2b0a0d0fc415f52b309b242273d7537271be63c5f440601'
SCALE=.7350562589429747
FORK='5406e5f6c51e495ad84f4f2f44bd293fb864b4ebdfaddc02a57ede61c95bf605'


def head(path,device):
    from sensitivity_read import load
    from sensitivity_model import network
    z=load(Path(path),BUNDLE)
    assert z['choice']['name']=='one44' and z['choice']['factor']==SCALE
    dev=torch.device(device)
    devices=[0 if dev.index is None else dev.index] if dev.type=='cuda' else []
    with torch.random.fork_rng(devices=devices),torch.device('cpu'):
        net=network(z['models'][2],44,dev)
    return z['stats'].to(dev),net


def coefficients(model,policy,mu,value,hazards,age,task):
    from sensitivity_model import standardized,risk,SCALE as norm
    stats,net=model
    assert policy.shape==(len(mu),150) and mu.shape[1]==8 and hazards.shape==(len(mu),2)
    x=torch.cat((policy,mu,value[:,None],hazards.float()),dim=1)
    f=standardized(x,age,task,stats)
    beta=(net(f,risk(x))/norm).double()*SCALE
    torch._assert_async(torch.isfinite(beta).all(),'nonfinite action signal')
    return beta


def bounded(beta,spent):
    """Motion in units of the unchanged Gaussian scale, before the final multiplier."""
    assert beta.ndim==2 and beta.shape[1]>=8 and len(spent)==len(beta)
    v=64.*beta[:,:8].double()
    q=v.square().sum(1)
    allowed=(.25-spent).clamp(0.,1./64.)
    step=torch.minimum(allowed,q)
    unit=v*(step/q.clamp_min(1.e-100)).sqrt()[:,None]
    return unit,spent+step


def noise_beta(beta,eps):
    from sensitivity_model import basis
    return (basis(eps.double(),44)*beta).sum(1)
