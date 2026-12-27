"""Audit pre-action feedback independent of observed success or the training program."""
from pathlib import Path
import os,sys
from types import SimpleNamespace
import torch
from aim_live import ARMS,constants,feedback,direction,fixed,networks,Advice,BASE,FIELDS
from sense_actor import FORK,head
from focus_motion import inputs
from actor_audit import network,inference
from focus_motion import value_network
from state_risk import load,digest
from steer_source import ORIGINAL
from reach_source import source
from fork_head import load_frozen


def identities():
    torch.manual_seed(937)
    for dtype in (torch.float64,torch.float32):
        n=400
        x=torch.randn(n,8,dtype=dtype)
        s=torch.linspace(.15,2.3,8,dtype=dtype)
        sd=s*torch.exp(torch.randn(n,8,dtype=dtype)*.7)
        mu=x+torch.randn_like(x)*s
        mu[:4]=x[:4]
        sd[:4]=s
        b=torch.randn(n,8,dtype=dtype)*.0006
        b[:23]*=10
        b[4:9]=0
        b[9,3]=-1.e-30
        b[10]=1.e-20
        b[11]*=1.e3
        d=(mu.double()-x.double())/s.double()
        ref,_=direction(b)
        axes=torch.eye(8,dtype=torch.double)*8**.5
        eps=torch.cat((axes,-axes))
        for k in ARMS:
            u,cut,t,diag=feedback(k,mu,sd,x,s,b)
            ray,g=constants(k)
            assert torch.equal(t,ref)
            assert u.norm(dim=1).max()<=.25+1.e-12 and cut.dtype==torch.bool
            mat=(t[:,:,None]*t[:,None,:])/t.square().sum(1)[:,None,None].clamp_min(1.e-70) if ray else torch.eye(8,dtype=torch.double)
            diff=(mat@(g*t-d)[:,:,None]).squeeze(2)
            z=diff*(sd.double()/s.double())
            factor=(1./(4*z.norm(dim=1)).clamp_min(1.))
            torch.testing.assert_close(u,z*factor[:,None],rtol=1.e-11,atol=2.e-13)
            h=eps@u.T
            torch.testing.assert_close(h.mean(0),torch.zeros(n,dtype=torch.double),rtol=0.,atol=1.e-15)
            score=eps[:,None,:]/sd.double()[None]
            gain=(score*h[:,:,None]).mean(0)
            torch.testing.assert_close(gain,factor[:,None]*diff/s.double(),rtol=1.e-10,atol=1.e-12)
            scale=(eps[:,None,:]**2-1.)*h[:,:,None]
            assert scale.mean(0).abs().max()<1.e-12
            torch.testing.assert_close(diag[:,0],diag[:,1]+diag[:,2])
            torch.testing.assert_close(diag[:,3],diff.square().sum(1))
            assert (diag[:,11]>=0.).all()
            torch.testing.assert_close(u[:4],g*t[:4])
            if ray:
                assert not u[4:9].any()
            else:
                assert u[4:9].any()
        b.zero_()
        b[:,0]=1./1024.
        d=torch.zeros_like(mu)
        d[:,1]=.4
        d[1,0]=.25
        y=x+d*s
        for k in ARMS:
            u,_,_,_=feedback(k,y,sd,x,s,b)
            assert u[1,0]<0 and (u[0,0]>0)==k.endswith('step')
            assert bool(u[0,1]<0)==k.startswith('aim')


@torch.inference_mode()
def replay(root):
    torch.set_num_threads(2)
    obs,age,task=inputs(root)
    path,_=source(root,ORIGINAL)
    assert digest(path)==BASE
    os.environ['NIST_AIM_INITIAL']=str(path)
    os.environ['FORK_FILE']=str(Path('anchor85pilot/forkhead76.pt'))
    before=torch.get_rng_state()
    nets=networks(path,'cpu')
    ranker=load_frozen(Path(os.environ['FORK_FILE']),FORK,'cpu')['model']
    model=head(Path('Sensitivity88v1Sealed.pt'),'cpu')
    assert torch.equal(before,torch.get_rng_state())
    init=load(path)
    m=network(obs)
    c=value_network(obs)
    c.load_state_dict(init['critic_state_dict'],strict=True)
    mu,sd=inference(m,obs,init['actor_state_dict'])
    n=1024
    obs=obs[:n]
    age,task=age[:n],task[:n]
    expected=c(obs).flatten()
    x,s,v,risk,b=fixed(nets,ranker,model,obs,age,task)
    assert torch.equal(x.double(),mu[:n]) and torch.equal(s.double(),sd)
    assert torch.equal(v,expected) and b.shape==(n,8)
    toy=SimpleNamespace(params={'model':ranker},sense=model)
    n=128
    age,task=age[:n],task[:n]
    obs=obs[:n]
    for k in ARMS:
        eps=torch.randn(32,n,8)
        adv=torch.randn(32,n,1)
        old=adv.clone()
        aa=Advice(k,n,32,'cpu')
        before=torch.get_rng_state()
        _,_,_,_,orig=fixed(nets,ranker,model,obs,age,task)
        x=nets[0](obs,stochastic_output=False)
        u,_=direction(orig)
        for j in range(32):
            aa.observe(j,toy,obs,x,s.expand(n,8),age,task,eps[j])
        aa.apply(adv)
        z=aa.export()
        assert len(z['examples'])==1 and z['fields']==FIELDS and z['tag']==k
        assert z['examples'][0]['items'][0]['perception'].shape==(n,2304)
        expected=old+(u*eps.double()).sum(2,keepdim=True).float()*int(k.endswith('step'))
        assert torch.equal(adv,expected) and torch.equal(before,torch.get_rng_state())
    print('PASS 72k actor and critic on fixed inputs, all four 32-step shifts, exact null arms at reference')


if __name__=='__main__':
    torch.set_num_threads(2)
    identities()
    print('PASS two precisions, anisotropic noise, zero direction, overshoot, 16-point gradient quadrature')
    if len(sys.argv)>1:
        replay(Path(sys.argv[1]))
