"""Vector-Jacobian products on stored first actions at a frozen split, before normalization."""
import sys
from pathlib import Path
import json
import numpy as np
import torch
from tensordict import TensorDict
from freeze_report import POLICY,sha
from sibling_residual import HEAD,iterate,BASE
from sibling_analysis import measure

RESIDUAL='d2bcd88d6accbcb51e43599b1e3a553cb9e598f2d55a8982d489a95dc8340afe'


def network(obs):
    from isaaclab_tasks.contrib.nist.config.agents.models import SimBaModel
    enc=dict(perception=dict(class_name='isaaclab_tasks.contrib.nist.config.agents.models:MLPEncoder',
                             output_dim=128,hidden_dims=[256],activation='elu',last_activation='elu'))
    noise=dict(class_name='GaussianDistribution',std_type='scalar',init_std=1.)
    return SimBaModel(obs[:2],dict(actor=['policy','perception']),'actor',8,activation='swish',
                      obs_normalization=True,encoder_cfg=enc,distribution_cfg=noise).eval()


def directions(adv,weight,mean,sigma,actions,use):
    """Two independent scores at identical observations. H exchanges advantages only."""
    n=len(weight)
    assert adv.shape==(n,2) and mean.shape==sigma.shape==actions.shape==(n,2,8)
    assert use.shape==(n,4) and sigma.min()>0 and (weight>0).all()
    c=torch.stack((adv,adv.flip(1)),0)*weight[None,:,None]/2.
    c=use.T[:,None,:,None]*c[None]
    e=(mean-actions)/sigma
    def how(delta):
        return (c[...,None]*delta).sum(-2)
    return how(e/sigma),how((1.-e.square())/sigma)


def vectors(net,data,info,device='cpu'):
    """Gaussian log-density derivatives at recorded means, Jacobian at reconstructed inputs."""
    n=len(data)
    assert n and np.array_equal(info['src'].numpy(),data[:,0])
    selected=torch.tensor(data[:,8:12],device=device,dtype=torch.float)
    obs=TensorDict({k:z.to(device) for k,z in info['observed'].items()},batch_size=[n])
    assert selected.sum()==96
    if device!='cpu':
        idx=torch.zeros(4096,dtype=torch.long,device=device)
        ix=info['src'].to(device)
        idx[ix]=torch.arange(n,device=device)
        mu=net(obs[idx])[ix]
    else:
        mu=net(obs)
    std=net.distribution.std_param
    mean,sd=(z.to(device) for z in info['dist'])
    assert torch.equal(sd,std[None,None].expand_as(sd)) and sd.shape==mean.shape
    gap=(mu.detach()[:,None]-mean).abs()
    if device!='cpu':
        assert gap.max()<=1.e-5, gap.max().item()
    coeff=info['adv'].to(device)
    w=torch.tensor(data[:,3],device=device,dtype=coeff.dtype)
    da,db=directions(coeff,w,mean,sd,info['actions'].to(device),selected)
    params=[p for p in net.parameters() if p.requires_grad]
    vectors=[]
    for g,h in zip(da.flatten(0,1),db.flatten(0,1),strict=True):
        val=(g*mu+h*std).sum()
        grad=torch.autograd.grad(val,params,retain_graph=True)
        vectors.append(torch.cat([z.flatten() for z in grad]))
    result=torch.stack(vectors).reshape(4,2,-1)
    assert result.shape==(4,2,1749136) and result.isfinite().all()
    return result,gap.max().item(),(gap/sd).max().item()


def grams(data):
    """The two devices are summed before forming any inner products."""
    assert data.shape==(64,4,2,1749136)
    result=[]
    for age in range(4):
        group=[]
        for j in range(4):
            c=data[age::4,j].transpose(0,1).reshape(32,-1)
            z=np.zeros((32,32))
            for part in c.split(65536,1):
                u=part.double()
                z+=(u@u.T).numpy()
            group.append(z)
        result.append(group)
    return np.array(result)


def run(root,proof,centers,actor,residual,device):
    assert sha(actor)==POLICY and sha(residual)==RESIDUAL
    assert device in ('cpu','cuda')
    torch.manual_seed(76311)
    if device=='cuda':
        torch.backends.cuda.matmul.allow_tf32=True
    f=torch.load(actor,weights_only=True,map_location='cpu')
    cube=torch.empty((64,4,2,1749136))
    fix=json.loads(residual.read_bytes())
    max_abs=0.
    max_scaled=0.
    model=None
    for i,j,x,info in iterate(root,proof,centers):
        if model is None:
            obs=TensorDict(info['observed'],batch_size=[len(x)])
            model=network(obs)
            model.load_state_dict(f['actor_state_dict'],strict=True)
            model=model.to(device).eval()
        result,a,b=vectors(model,x,info,device)
        max_abs=max(a,max_abs)
        max_scaled=max(b,max_scaled)
        if not j:
            cube[i-4000].copy_(result.cpu())
        else:
            cube[i-4000]+=result.cpu()
    assert max_scaled<.5
    matrices=grams(cube)
    out=measure(matrices)
    for k,row in out['arms'].items():
        rho=fix['arms'][k]['all']['weighted']
        row['raw_ratio']=rho
        row['squared_advantage_change']=[.25-rho,1.-2*rho]
    return dict(archive=BASE,residual=RESIDUAL,model=POLICY,device=device,workers=128,dimensions=cube.size(-1),
                max_abs=max_abs,max_scaled=max_scaled,**out)


if __name__=='__main__':
    torch.set_num_threads(3)
    print(json.dumps(run(*map(Path,sys.argv[1:6]),sys.argv[6]),indent=2,allow_nan=False))
