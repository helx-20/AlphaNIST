"""Finite episodes with a repeated opening, a prefix and a pair ending at different times."""
from types import SimpleNamespace
from unittest.mock import patch
import torch
from test_control_fit import Net
from control_batch import pack,unpack,FitTape
from control_fit import WIDTH,equations
from control_cross import HeldTape,eligible
from control_rows import layout
from control_credit import configure,PILOT,FORMAL


def risk():
    h={'mu':torch.zeros(294),'sd':torch.ones(294)}
    for j,i,k in [(0,294,256),(2,256,256),(4,256,3)]:
        h[f'layers.{j}.weight']=torch.randn(k,i)*.02
        h[f'layers.{j}.bias']=torch.randn(k)*.04
    return h


def store(net,n):
    p=torch.randn(32,n,150)
    c=torch.randn(32,n,2304)
    mu=net({'policy':p})
    s=net.distribution.std_param.expand_as(mu)
    return SimpleNamespace(values=torch.randn(32,n,1),observations=dict(policy=p,perception=c),
                           actions=mu+s*torch.randn_like(mu),distribution_params=(mu,s))


def direct(net,params,args):
    obs,action,mean,sigma=args
    with torch.enable_grad():
        mu=net(obs)
        centered=mean+(mu-mu.detach())
        ll=-torch.distributions.Normal(centered,net.distribution.std_param).log_prob(action).sum(1)
        return torch.stack([torch.cat([p.flatten() for p in torch.autograd.grad(z,params,retain_graph=True)])
                            for z in ll]).double()


@torch.no_grad()
def run():
    torch.manual_seed(248)
    encoder=risk()
    actor=Net()
    params,_,dim=layout(actor)
    first=configure(FORMAL[0][1],encoder,'cpu','',{})
    assert first.keywords['training'] and first.keywords['beta'] is None
    pilot=configure(PILOT,encoder,'cpu','',{})
    beta=pilot.keywords['beta']
    assert beta.shape==(WIDTH,) and not beta.requires_grad
    centers=tuple(torch.randn(dim,dtype=torch.double)*.005 for _ in range(2))
    scale=torch.rand(dim,dtype=torch.double)+.1
    held=HeldTape(encoder,beta,centers,scale,True)
    fit=FitTape(encoder,centers,True)
    ids=[123456,654321,0,1]
    data={k:[] for k in ids}
    for t in (0,32):
        st=store(actor,3)
        age=torch.arange(t,t+32)[:,None].expand(32,3).clone()
        time=age[:,0].clone()
        age[time>=9,0]-=9
        adv=torch.randn(32,3)
        lane=torch.tensor([0,0,1,2])
        frame=pack(st,adv,age,lane)
        pre=torch.stack((time<9,(time>=9)&(time<44)))
        tails=eligible(torch.stack((time<36,time<52)),t,torch.tensor([8,8]))
        keep=torch.cat((pre,tails))
        fit.add(ids[:2],frame[:2],pre)
        with patch('stream_scores.DIM',dim):
            held.add(actor,st,lane,ids,frame,keep,None)
        for key,row,mask in zip(ids,frame,keep,strict=True):
            data[key].append(row[mask])
    coef=[]
    true=[]
    diag=[]
    for k in ids:
        tape=torch.cat(data[k])
        args,x,adv=unpack(encoder,tape)
        score=direct(actor,params,args)
        y=adv.double()@score
        g=x@beta
        true.append(torch.stack((y,score.sum(0),g@score)))
        if k>=4096:
            w=1.7 if k==ids[0] else .27
            h=score@(y-len(x)*sum(centers)/2.)
            coef.append(equations(x,x.new_full((len(x),),w),score.square().sum(1),h,adv))
        diag.append(torch.stack((score.square().sum(),(g[:,None]*score).square().sum())))
    z=torch.stack(true)
    diag=torch.stack(diag)
    w=torch.tensor([1.7,.27])
    dt=torch.tensor([9,35])
    fit.closed(actor,ids[:2],z[:2,0].float(),dt,w)
    fitdata=fit.finish()
    for k in ('normal','rhs','totals'):
        torch.testing.assert_close(fitdata[k],coef[0][k]+coef[1][k],atol=.01,rtol=5.e-5)
    held.close(ids[:2],z[:2,0].float(),dt,w,False)
    pair=torch.tensor([[28,44]])
    y=z[2]-z[3]
    held.close([0],y[:1].float(),pair,torch.ones(1),True)
    out=held.finish()
    torch.testing.assert_close(out['ref_diag'],diag[:2]*w.double()[:,None].square(),rtol=5.e-6,atol=1.e-6)
    torch.testing.assert_close(out['pair_diag'],(diag[2:3]+diag[3:])/4,rtol=5.e-6,atol=1.e-6)
    for key,X,times,weights in [('reference',z[:2],dt,w.double()),('pairs',y[None],torch.tensor([-16]),[.5])]:
        for j,(m,d,g) in enumerate(zip(X,times,weights,strict=True)):
            for i,h in enumerate((torch.ones_like(scale),scale)):
                for v in ([1.,0.,0.],[1.,-.3,0.],[1.,0.,-1.],[0.,.5,.7]):
                    a=torch.tensor(v,dtype=torch.double)
                    l,r=[(a@m-d*a[0]*c)*h*g for c in centers]
                    torch.testing.assert_close(a@out[key][j,i]@a,l@r,rtol=2.e-5,atol=1.e-6)


if __name__=='__main__':
    torch.set_num_threads(2)
    run()
    print('Repeated reference, prefix cancellation, complete paired score matrices and projections OK')
