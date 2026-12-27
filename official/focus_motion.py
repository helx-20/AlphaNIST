"""Action drift on the same historical inputs. Descriptive only, no outcomes or simulator calls."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from tensordict import TensorDict
from actor_audit import network,inference
from state_risk import digest,load
from sense_actor import head,coefficients,FORK,BUNDLE
from fork_head import load_frozen,representation
from guard import limits
from focus_live import direction
from focus_panel import ARMS,AGES,origin,label,LOCK
from reach_source import source
from steer_source import ORIGINAL
from steer_policy import BASE

INPUT='1dae518ba9d9c85109d5ddd99916c44070fd6457acce8eebaacff43e0ddbd9fa'
SNAP='95cc37b7206a80ddf1cd6890c95b71652fabf048fad1bb41a540fafec4fad0fd'
HERE=Path(__file__).resolve().parent


def inputs(root):
    p=root/'balanced20/branchGate53/sources.pt'
    assert digest(p)==INPUT
    f=load(p)
    assert f['cfg']['sha']==SNAP and f['cfg']['arms']==['uniform','safety','equal']
    ix=torch.arange(28800).reshape(96,5,3,20)[:,:,0].flatten()
    s=f['states']
    age=s['age'][ix]
    task=s['cell'][ix].long()%5
    assert torch.equal(task,torch.arange(5).repeat_interleave(20).repeat(96))
    assert ((age>0)&(age<350)).all() and (s['fan'][ix]==1).all()
    obs=TensorDict({k:s['obs_'+k][ix] for k in ['policy','perception']},batch_size=len(ix))
    assert obs['policy'].shape==(9600,150) and obs['perception'].shape==(9600,2304)
    return obs,age,task


def value_network(obs):
    from isaaclab_tasks.contrib.nist.config.agents.models import SimBaModel
    enc=dict(perception=dict(class_name='isaaclab_tasks.contrib.nist.config.agents.models:MLPEncoder',
                    output_dim=128,hidden_dims=[256],activation='elu',last_activation='elu'))
    return SimBaModel(obs[:2],dict(critic=['policy','perception']),'critic',1,activation='swish',
                      obs_normalization=True,encoder_cfg=enc,distribution_cfg=None).eval()


def clipped(mu,sd):
    """Analytic mean after the seven symmetric arm clips. Work only in raw policy units."""
    assert mu.ndim==2 and mu.shape[1]==8 and sd.shape==(8,)
    assert mu.dtype==sd.dtype==torch.double and (sd>0).all()
    cap=limits('cpu',.9).double()
    m=mu[:,:7]
    s=sd[:7]
    a,b=(-cap-m)/s,(cap-m)/s
    inside=torch.special.ndtr(b)-torch.special.ndtr(a)
    phi=lambda q:torch.exp(-q.square()/2)/(2*torch.pi)**.5
    mean=m*inside+s*(phi(a)-phi(b))+cap*(torch.special.ndtr(-b)-torch.special.ndtr(a))
    assert (mean.abs()<=cap+1.e-10).all() and ((0<=inside)&(inside<=1)).all()
    return mean,1-inside.prod(1)


def projection(x,u):
    """Pooled least squares. A value of 1 means the same parallel component as one advice step."""
    assert x.shape==u.shape and x.ndim==2 and torch.isfinite(x).all() and torch.isfinite(u).all()
    xx,uu,xu=(v.sum(1).mean().item() for v in (x.square(),u.square(),x*u))
    assert uu>0
    a=xu/uu
    residue=(x-a*u).square().sum(1).mean().item()
    assert abs(xx-residue-a*a*uu)<1.e-8*max(1,xx)
    return dict(n=len(x),motion=xx**.5,advice=uu**.5,coefficient=a,orthogonal=residue**.5,
                cosine=xu/(xx*uu)**.5 if xx>0 else None)


def measure(start,later,u,task):
    x,s=start
    y,z=later
    assert x.shape==y.shape==u.shape and task.shape==x.shape[:1]
    assert (torch.linalg.vector_norm(u,dim=1)<=.25+1.e-10).all()
    raw=(y-x)/s
    old,old_p=clipped(x,s)
    new,new_p=clipped(y,z)
    step,_=clipped(x+u*s,s)
    d=(new-old)/s[:7]
    v=(step-old)/s[:7]
    mean_kl=.5*raw.square().sum(1)
    scale_kl=.5*((z/s).square()-1-2*torch.log(z/s)).sum()
    assert torch.isfinite(scale_kl) and scale_kl>=-1.e-10
    groups=[task>=0]+[task==j for j in range(5)]
    out=[]
    for g in groups:
        out.append(dict(all8=projection(raw[g],u[g]),arm7=projection(raw[g,:7],u[g,:7]),
                        executed7=projection(d[g],v[g]),gripper_rms=float(raw[g,7].square().mean().sqrt()),
                        clipped_before=float(old_p[g].mean()),clipped_after=float(new_p[g].mean()),
                        mean_kl=float(mean_kl[g].mean()),scale_kl=float(scale_kl)))
    return out


@torch.inference_mode()
def run(root,a):
    assert a in AGES and digest(HERE/'FOCUS_TRAIN_CN.md')==LOCK
    torch.set_num_threads(2)
    torch.manual_seed(891)
    obs,age,task=inputs(root)
    net=network(obs)
    path,rec=source(root,ORIGINAL)
    assert digest(path)==rec['sha']==BASE and rec['age']==72000
    ck=load(path)
    mu,sd=inference(net,obs,ck['actor_state_dict'])
    value=value_network(obs)
    value.load_state_dict(ck['critic_state_dict'],strict=True)
    critic=torch.cat([value(batch) for batch in obs.split(1024)]).flatten()
    risk=load_frozen(Path('anchor85pilot/forkhead76.pt'),FORK,'cpu')['model']
    model=head(Path('Sensitivity88v1Sealed.pt'),'cpu')
    cloud=obs['perception'].reshape(len(obs),768,3)[:,::16].flatten(1)
    p=representation(risk,torch.cat((obs['policy'],cloud),1),critic,age)[:,256:258]
    b=coefficients(model,obs['policy'],mu.float(),critic,p,age,task)
    u,cap=direction(b)
    rows={}
    for m in ARMS:
        name=label(m,a)
        f,v=origin(m,a).source(root,name)
        assert digest(f)==v['sha'] and v['age']==a*1000
        out=inference(net,obs,load(f)['actor_state_dict'])
        rows[m]=dict(label=name,sha=v['sha'],sd=out[1].tolist(),metrics=measure((mu,sd),out,u,task))
    assert len(set(v['sha'] for v in rows.values()))==len(ARMS)
    return dict(age=a,code=digest(Path(__file__)),samples=len(task),inputs=INPUT,initial=BASE,origin=SNAP,
                seal=LOCK,head=BUNDLE,risk=FORK,sd=sd.tolist(),limited=int(cap.sum()),rows=rows)


if __name__=='__main__':
    assert len(sys.argv)==3
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=1,allow_nan=False))
