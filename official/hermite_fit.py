"""Learn a predictable state-to-polynomial map. Selection never sees the calibration or test batches."""
import math
import torch
from torch import nn
from hermite_path import FEATURES,LABELS,expected_rows
from hermite_poly import components,WIDTHS
from hermite_runtime import SEED
from single_cost import precise

BATCH=4096
EPOCHS=12


def network(width):
    assert width in WIDTHS
    h=nn.Sequential(nn.Linear(FEATURES,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,width))
    with torch.no_grad():
        h[-1].weight.zero_()
        h[-1].bias.zero_()
    return h


def moments(data,sigma,energy):
    assert data.shape[1]==LABELS and len(data)>0 and math.isfinite(energy) and energy>0.
    assert sigma.shape==(8,) and sigma.dtype==torch.float32 and (sigma>0.).all()
    d=sigma.double().square().reciprocal()
    a=torch.zeros(2,FEATURES,dtype=torch.double,device=data.device)
    total=d.new_zeros(())
    for row in data.split(BATCH*8):
        assert torch.isfinite(row).all()
        x,q,_,_,_,ww=expected_rows(row)
        assert (ww>0.).all()
        a[0]+=x.double().sum(0)
        a[1]+=x.double().square().sum(0)
        total+=((q.diagonal(dim1=1,dim2=2).double().sum(1)+2*d.sum())*ww).sum()
    assert total>0. and torch.isfinite(total)
    mu,z=a/len(data)
    sd=(z-mu.square()).clamp_min(1.e-12).sqrt()
    scale=math.sqrt(energy/float(total))
    return dict(stats=torch.stack((mu,sd)).float(),sigma=sigma,unit=scale,rows=len(data),
                energy=energy,score_energy=float(total),weight=float(total)/len(data))


def standardized(x,prep):
    mu,std=prep['stats']
    return ((x-mu)/std).clamp(-6.,6.)


def terms(net,data,prep):
    x,q,e,u,v,w2=expected_rows(data)
    pred=net(standardized(x,prep))
    d=prep['sigma'].square().reciprocal().expand_as(e)
    ph,k=components(pred,q,d,e,u,v)
    # Unit scaling is global, not a per-row change of objective.
    return w2*ph,w2*k/prep['unit']


def metric(a,b):
    assert math.isfinite(a) and math.isfinite(b) and a>=0.
    if a==0.:
        assert b==0.
        return None
    score=b*b/a
    assert math.isfinite(score)
    return score


def choose(history):
    assert len({(v['width'],v['epoch']) for v in history})==len(history)
    for v in history:
        assert v['width'] in WIDTHS and 1<=v['epoch']<=EPOCHS
        assert v['score']==metric(v['phi'],v['projection'])
    seen=[v for v in history if v['score'] is not None]
    assert seen,'all actions controls are zero'
    return max(seen,key=lambda v:(v['score'],-v['width'],-v['epoch']))


@torch.no_grad()
def check(net,data,prep):
    net.eval()
    s=torch.zeros(2,device=data.device,dtype=torch.double)
    for batch in data.split(BATCH):
        p,k=terms(net,batch,prep)
        s[0]+=p.double().sum()
        s[1]+=k.double().sum()
    a,b=(s*prep['unit']**2).tolist()
    return a,b,metric(a,b)


def fit(train,select,sigma,energy,*,epochs=EPOCHS,verbose=False):
    dev=train.device
    assert select.device==dev==sigma.device and len(select)>0 and 1<=epochs<=EPOCHS
    assert not train.requires_grad and not sigma.requires_grad and not select.requires_grad
    hist=[]
    best=state=None
    prep=moments(train,sigma,energy)
    with precise():
        for w in WIDTHS:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(SEED+w)
                net=network(w).to(dev)
            rng=torch.Generator(device=dev).manual_seed(SEED+w)
            opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
            for epoch in range(1,epochs+1):
                net.train()
                total=0
                for k in torch.randperm(len(train),device=dev,generator=rng).split(BATCH):
                    opt.zero_grad(set_to_none=True)
                    ph,u=terms(net,torch.index_select(train,0,k),prep)
                    loss=(ph-2.*u).mean()/prep['weight']
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(),1.)
                    opt.step()
                    total+=len(k)
                assert total==len(train)
                a,b,value=check(net,select,prep)
                row=dict(width=w,epoch=epoch,phi=a,projection=b,score=value)
                hist.append(row)
                if verbose:
                    print('SELECT',w,epoch,a,b,value,flush=True)
                if value is not None and (best is None or value>best['score']):
                    best=row
                    state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    assert best==choose(hist) and state is not None
    assert len(hist)==epochs*len(WIDTHS)
    cpu={k:v.detach().cpu().clone() if torch.is_tensor(v) else v for k,v in prep.items()}
    return dict(history=hist,selected=best,state=state,prep=cpu,validation=len(select))


def predict(fit,dev):
    best=choose(fit['history'])
    assert best==fit['selected']
    with torch.random.fork_rng(devices=[]):
        net=network(best['width'])
    net.load_state_dict(fit['state'],strict=True)
    net.to(dev).eval().requires_grad_(False)
    prep=fit['prep'].copy()
    assert prep['stats'].shape==(2,FEATURES) and prep['unit']>0.
    assert (prep['stats'][1]>0.).all() and torch.isfinite(prep['stats']).all()
    prep['stats']=prep['stats'].to(dev)
    @torch.no_grad()
    def apply(x):
        with precise():
            beta=net(standardized(x,prep))*prep['unit']
        torch._assert_async(torch.isfinite(beta).all(),'invalid control')
        return beta
    return apply
