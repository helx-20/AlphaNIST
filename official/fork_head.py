"""Predict the value of an independent environmental fork before either action is sampled."""
import torch
import torch.nn.functional as F


def representation(net,observation,value,age):
    """Use a frozen risk network, even if a separate net updates the initial-state law."""
    assert observation.ndim==2 and observation.size(1)==294 and value.shape==age.shape==(len(observation),)
    x=((observation-net['mu'])/net['sd']).clamp(-10.,10.)
    for i in (0,2):
        x=F.linear(x,net[f'layers.{i}.weight'],net[f'layers.{i}.bias']).relu()
    logits=F.linear(x,net['layers.4.weight'],net['layers.4.bias'])
    prob=logits.softmax(1)
    risk=torch.cat([prob[:,1:],prob[:,1:].sum(1,keepdim=True)],1).clamp(0.,1.)
    t=age.to(x).clamp(32,128)/128.
    v=value.to(x)
    small=torch.stack([t,t.square(),v,v.square(),(1.-v).abs().clamp_min(.0001).log()],1)
    out=torch.cat([x,risk,risk.clamp_min(1.e-7).log(),small],1).double()
    assert out.shape==(len(v),267)
    torch._assert_async(torch.isfinite(out).all(),'nonfinite fork features')
    return out


def solve(x,y):
    """Signed targets, log link, unit ridge. Fit an arithmetic mean, not a log target."""
    assert x.device.type=='cpu' and x.dtype==y.dtype==torch.double
    assert x.ndim==2 and y.shape==(len(x),) and torch.isfinite(y).all()
    n=len(x)
    m=y.mean()
    assert m>0 and n>=2
    a=torch.cat((torch.ones_like(y[:,None]),x),1)
    penalty=torch.ones(a.size(1),dtype=a.dtype)
    penalty[0]=0.
    beta=torch.zeros_like(penalty)
    z=y/m
    reg=penalty.diag()
    def loss(b):
        f=a@b
        return (f.exp()-z*f).mean()+.5*b[1:].square().sum()
    for step in range(80):
        mu=(a@beta).exp()
        grad=a.T@(mu-z)/n+penalty*beta
        if grad.abs().max()<2.e-9:
            break
        jac=a.T@(a*mu[:,None])/n+reg
        update=torch.linalg.solve(jac,grad)
        delta=grad@update
        assert delta>=0 and torch.isfinite(delta)
        if delta<1.e-17:
            break
        base=loss(beta)
        for k in range(50):
            size=2.**(-k)
            candidate=beta-size*update
            if loss(candidate)<=base-.01*size*delta+2.e-15:
                beta=candidate
                break
        else:
            raise ValueError('no descent')
    assert torch.isfinite(beta).all() and grad.abs().max()<2.e-7,(step,grad.abs().max())
    return beta,m


def fit_xy(features,targets):
    assert features.dtype==targets.dtype==torch.double and torch.isfinite(features).all()
    assert targets.shape==(len(features),2)
    s,m=torch.std_mean(features,dim=0,correction=0)
    s=s.clamp_min(1.e-5)
    x=((features-m)/s).clamp(-5.,5.)
    coef,offset=zip(*(solve(x,y) for y in targets.T),strict=True)
    return dict(mu=m,sd=s,coef=torch.stack(coef,1),scale=torch.stack(offset))


def predict_xy(params,features):
    x=((features-params['mu'])/params['sd']).clamp(-5.,5.)
    beta=params['coef']
    assert beta.shape==(x.size(1)+1,2)
    y=(x@beta[1:]+beta[0]).clamp(-6.,6.).exp()*params['scale']
    y[:,1].clamp_(1.,350.)
    torch._assert_async((torch.isfinite(y)&(y>0)).all(),'invalid conditional estimates')
    return y


def forecast(record,x,v,age):
    return predict_xy(record['params'],representation(record['model'],x,v,age))


def merit(pred,weight):
    assert pred.shape==(len(weight),2) and weight.ndim==1
    torch._assert_async(((weight>0)&(weight<2.097)).all(),'invalid importance weight')
    return pred[:,0]*weight.double().square()/pred[:,1].clamp_min(8.)


def load_frozen(file,digest,device):
    from hashlib import sha256
    from pathlib import Path
    file=Path(file)
    assert sha256(file.read_bytes()).hexdigest()==digest
    record=torch.load(file,map_location=device,weights_only=True)
    assert sha256(file.read_bytes()).hexdigest()==digest and record['version']==1
    assert record['blocks']==list(range(3000,3064))
    assert list(record['params']['coef'].shape)==[268,2]
    return record
