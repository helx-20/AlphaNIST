"""Boundary and direct full-batch score identities for natural-reset paired forks."""
import torch
from types import SimpleNamespace
from unittest.mock import patch

from whole_labels import portions,variants,length
from whole_gradient import inspect,actor_grad,CANDIDATE
from whole_rollout import Trial
from freeze_gradient import normalize


def rejected(f):
    try:
        f()
    except AssertionError:
        return
    raise AssertionError('invalid input accepted')


def test_segments():
    torch.manual_seed(665)
    shape=(32,19)
    x=torch.randn(shape)
    done=torch.zeros(shape,dtype=torch.bool)
    w=2*torch.ones(shape)
    edges={}
    for i in (0,8,16,24):
        s=torch.tensor([0,1])
        d=torch.tensor([2,3])
        if i:
            done[i-1,d]=True
        edges[i]=(s,d,torch.tensor([1.,1.5]))
        w[i,torch.cat([s,d])]=torch.tensor([.5,.75,.5,.75])
    done[0,2]=True
    done[9,2]=True
    done[25,3]=True
    assert length(done,0,d).tolist()==[1,8]
    assert length(done,24,d).tolist()==[8,2]
    assert length(done,31,d).tolist()==[1,1]
    first,swap,mask,cost=portions(x,edges,done,w)
    assert [z[3] for z in cost]==[9,10,16,10]
    for i in edges:
        assert torch.equal(swap[i,d],x[i,s]) and torch.equal(swap[i,s],x[i,d])
    z=(x-x.mean())/(x.std()+1.e-8)
    y=variants(x,z,first,swap,mask)
    assert set(y)==set(CANDIDATE)
    assert torch.equal(first,x*mask)
    assert torch.equal(y['fixed'][~mask],y['original'][~mask])
    x1=x.clone()
    for i in edges:
        x1[i,s]-=.5*x[i,d]
        x1[i,d]-=.5*x[i,s]
    assert torch.equal(y['updated'],(x1-x1.mean())/(x1.std()+1.e-8))
    no,sw,m,c=portions(x,{},done,w)
    assert not c and not no.any() and not sw.any()
    assert torch.equal(variants(x,z,no,sw,m)['updated'],z)
    rejected(lambda:portions(x,edges,done,w*2))
    done[15,2]=False
    rejected(lambda:portions(x,edges,done,w))
    rejected(lambda:variants(x,z+.1,first,swap,mask))


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.is_recurrent=False
        self.first=torch.nn.Linear(3,2)
        self.sd=torch.nn.Parameter(torch.tensor([.2,.6]))

    def forward(self,obs,stochastic_output=True):
        self.d=torch.distributions.Normal(self.first(obs),self.sd)
        self.output_entropy=self.d.entropy().sum(-1)
        return self.d.sample()

    def get_output_log_prob(self,y):
        return self.d.log_prob(y).sum(-1)


def test_actor():
    torch.manual_seed(6654)
    x=torch.randn(32,4096,3)
    actor=Tiny()
    s,d=torch.tensor([1]),torch.tensor([5])
    for i in range(0,32,8):
        x[i,d]=x[i,s]
    with torch.no_grad():
        acts=actor(x)
        old=actor.get_output_log_prob(acts)
        raw=torch.randn(32,4096)
        raw[8,s]=90.
        adv=(raw-raw.mean())/(raw.std()+1.e-8)
        w=torch.rand_like(adv)+.5
        dones=torch.zeros_like(adv).bool()
        events={}
        for i in range(0,32,8):
            if i:
                dones[i-1,d]=True
            dones[i,d]=True
            dones[i,s]=True
            w[i,d]=w[i,s]=.75
            events[i]=(s,d,torch.tensor([1.5]))
    st=SimpleNamespace(step=32,returns=raw[...,None],values=torch.zeros_like(raw[...,None]),
                      dones=dones[...,None],advantages=adv[...,None],observations={'x':x},
                      distribution_params=(actor.d.mean,actor.d.stddev),actions=acts,actions_log_prob=old)
    p=Trial('head',None)
    for i in range(32):
        a=torch.ones(4096)
        if not i%8:
            a[s]=a[d]=.5
        p.frame(a,i)
    val,audit=inspect(st,events,w,p.active,False)
    assert audit['carried']==0 and audit['first_steps']==8 and audit['changed']==8
    assert torch.equal(st.returns[...,0],raw) and torch.equal(st.advantages[...,0],adv)
    st.observations=x
    alg=SimpleNamespace(storage=st,actor=actor,entropy_coef=.006,clip_param=.2)
    size=sum(p.numel() for p in actor.parameters())
    before=torch.get_rng_state()
    with patch('whole_gradient.DIM',size),patch('torch.distributed.get_world_size',lambda:2),\
         patch('torch.distributed.all_reduce',lambda z:z.mul_(2)),\
         patch('whole_gradient.torch.random.fork_rng',new=mock_context):
        extra={}
        actual,gap=actor_grad(alg,w,val,changes=extra)
        before_extra,_=actor_grad(alg,w,val)
        assert tuple(extra)==('fixed','updated')
        for k,v in actual.items():
            assert torch.equal(before_extra[k],v)
        for k,v in extra.items():
            torch.testing.assert_close(actual['original']+v,actual[k],atol=1.e-6,rtol=1.e-5)
        blank={}
        actor_grad(alg,w,{k:val[k] for k in ('original','raw')},changes=blank)
        assert blank=={}
    assert torch.equal(before,torch.get_rng_state()) and gap<.005
    for k,v in val.items():
        actor(x)
        lp=actor.get_output_log_prob(acts)
        if k in ('raw','first','swap'):
            loss=-(lp*w*v).mean()
        else:
            y=-((lp-old).exp()*v+.006*actor.output_entropy)
            loss=(y*normalize(w).view_as(w)).mean()
        direct=torch.cat([z.flatten() for z in torch.autograd.grad(loss,list(actor.parameters()))])
        torch.testing.assert_close(actual[k],direct,atol=1.e-6,rtol=1.e-5)


original=torch.random.fork_rng


def mock_context(devices):
    return original(devices=[])


if __name__=='__main__':
    torch.set_num_threads(2)
    test_segments()
    test_actor()
    print('first termination, fresh destinations, fixed and recomputed scale, full score check ok')
