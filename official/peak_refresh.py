"""Isolated CPU risk refresh. The actor, simulator and original outcomes are read only."""
from pathlib import Path
from copy import deepcopy
import sys,json
import numpy as np
import torch
import torch.nn.functional as F
from refresh_fit import BATCH,LR,signature
from peak_labels import FIRST,read,digest,BASE,key
from critical_coverage import network

ARMS=('base','dense','joint')
RISK='2953acdad83464444779319fe76144b7d6dadef3a6e9d0923aaede0723b557a5'
SEED=1254529
INITIAL=-3.5


def cost(net,x,y,hit,arm,extra):
    assert arm in ARMS and y.shape==hit.shape and x.shape==(len(y),294)
    h=net.layers[:4](((x-net.mu)/net.sd).clamp(-10.,10.))
    logits=net.layers[4](h)
    label=torch.where(hit,torch.ones_like(y),y) if arm=='dense' else y
    loss=F.cross_entropy(logits,label,reduction='none')
    if arm=='joint':
        z=h@extra[:-1]+extra[-1]
        aux=F.binary_cross_entropy_with_logits(z,hit.float(),reduction='none')
        loss=loss+(y==0)*aux
    return loss


def update(old,x,y,hit,order,arm):
    assert x.shape[0]==len(y)==len(order)==len(hit)
    assert y.dtype==order.dtype==torch.long and hit.dtype==torch.bool
    assert len(y)%BATCH==0 and LR==1.e-4 and BATCH==2048
    assert torch.equal(order.sort().values,torch.arange(len(order)))
    assert arm in ARMS
    model=deepcopy(old).train()
    extra=torch.nn.Parameter(torch.cat([torch.zeros(256),torch.tensor([INITIAL])]))
    params=list(model.parameters())+([extra] if arm=='joint' else [])
    opt=torch.optim.Adam(params,lr=LR)
    for batch in order.split(BATCH):
        loss=cost(model,x[batch],y[batch],hit[batch],arm,extra).sum()/BATCH
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
        opt.step()
    model.eval()
    d=model.state_dict()
    assert all(torch.isfinite(p).all() for p in d.values())
    assert torch.equal(model.sd,old.sd) and torch.equal(model.mu,old.mu)
    assert signature(d)!=signature(old.state_dict())
    active=arm=='joint'
    assert bool(extra[:-1].abs().sum()>0)==active
    return model,extra.detach() if active else None


def fit(root):
    source=BASE/'peakAudit125formal.json'
    r=json.loads(source.read_bytes())
    x,c,a=read(root,'formal',r['version'],r['gpu'])
    assert r==a and FIRST==204800 and len(x)==245760
    old,sha=network(root,100)
    assert sha==RISK
    x=x[:FIRST].clone()
    y=torch.from_numpy(c['y'][:FIRST].copy())
    hit=torch.from_numpy(c['any'][:FIRST].copy())
    order=torch.randperm(FIRST,generator=torch.Generator().manual_seed(SEED))
    weights={}
    trained={}
    for arm in ARMS:
        n,e=update(old,x,y,hit,order,arm)
        trained[arm]=signature(n.state_dict())
        for k,v in n.state_dict().items():
            weights[arm+'.'+k]=v.numpy()
        if e is not None:
            weights['extra']=e.numpy()
    assert len(set(trained.values()))==len(ARMS)
    path=root/'peak125'/('refresh'+r['version']+'.npz')
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            assert set(z.files)==set(weights) and all(np.array_equal(z[k],v) for k,v in weights.items())
    else:
        with path.open('xb') as out:
            np.savez(out,**weights)
    return dict(source=digest(source),script=digest(Path(__file__)),sha=digest(path),prior=sha,
                lr=LR,batch=BATCH,steps=FIRST//BATCH,n=FIRST,seed=SEED,offset=INITIAL,
                x=key(x),order=key(order),trained=trained,version=r['version'],
                lib=digest(BASE/'refresh_fit.py'),labels=torch.bincount(y,minlength=3).tolist(),
                new_success=int((hit&(y==0)).sum()),timeout=int((hit&(y==2)).sum()),
                base=signature(old.state_dict()))


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(fit(Path(sys.argv[1])),sort_keys=True,allow_nan=False))
