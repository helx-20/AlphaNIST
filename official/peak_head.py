"""Auxiliary contact labels on the frozen training catalog, preserving the official loss target."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from scipy.optimize import minimize
from peak_labels import FIRST,read,digest,BASE,key
from critical_coverage import network

PENALTY=1.e-4
LABELS=('any','run')
METHODS=('base','half_any','half_run','union_any','union_run','prior')


@torch.no_grad()
def hidden(net,x):
    assert x.shape[1]==294 and x.dtype==torch.float32 and len(x)>0
    feats=[]
    logits=[]
    for u in x.split(8192):
        y=net.layers[:4](((u-net.mu)/net.sd).clamp(-10.,10.))
        z=net.layers[4](y)
        assert y.shape==(len(u),256) and torch.equal(z,net(u)) and torch.isfinite(z).all()
        feats.append(y)
        logits.append(z)
    return torch.cat(feats).double(),torch.cat(logits).double()


def objective(vec,x,z,y):
    # Reference class 0. Also works for conditional binary heads.
    c=z.size(1)-1
    assert y.dtype==torch.long and x.dtype==z.dtype==torch.float64
    a=torch.from_numpy(vec.reshape(x.size(1),c))
    pred=z.clone()
    pred[:,1:]+=x@a
    lp=pred.log_softmax(1)
    k=torch.arange(len(x))
    penalty=.5*PENALTY*a[:-1].square().sum()
    loss=-lp[k,y].mean()+penalty
    dp=lp.exp()
    dp[k,y]-=1
    grad=x.T@dp[:,1:]/len(x)
    grad[:-1]+=a[:-1]*PENALTY
    return loss.item(),grad.numpy().reshape(-1).copy()


def design(h,mu,sd):
    return torch.cat(((h-mu)/sd,torch.ones((len(h),1),dtype=torch.float64)),dim=1)


def linear(x,z,y):
    n=z.shape[1]
    assert y.min()==0 and y.max()==n-1 and len(y)==len(z)==len(x)
    v=np.zeros(x.size(1)*(n-1),dtype=np.float64)
    m=minimize(objective,v,args=(x,z,y),method='L-BFGS-B',jac=True,
               options={'maxiter':1000,'ftol':1.e-13,'gtol':1.e-8,'maxcor':25})
    err=float(np.abs(m.jac).max())
    assert m.success and err<2.e-6,(m.message,err)
    return torch.from_numpy(m.x.reshape(x.size(1),n-1)),dict(n=int(len(y)),iterations=int(m.nit),
                objective=float(m.fun),error=err,labels=torch.bincount(y,minlength=n).tolist())


def fit(h,z,c):
    sd,mu=torch.std_mean(h,dim=0,correction=0)
    # Keep dormant units at zero in the fit, with finite predictions outside.
    sd=sd.clamp_min(.01)
    x=design(h,mu,sd)
    y=torch.as_tensor(c['y'],dtype=torch.long)
    assert len(h)==len(y) and not np.any(c['run']&~c['any'])
    weights={'mu':mu,'sd':sd}
    receipts={}
    weights['bad'],receipts['bad']=linear(x,z,y)
    a=y==0
    ok=x[a].contiguous()
    off=torch.zeros(len(ok),2,dtype=torch.float64)
    for name in LABELS:
        targets=torch.as_tensor(c[name][a.numpy()],dtype=torch.long)
        weights[name],receipts[name]=linear(ok,off,targets)
    return weights,receipts


def scores(h,z,w):
    assert set(w)=={'mu','sd','bad','any','run'}
    x=design(h,w['mu'],w['sd'])
    a=z.clone()
    a[:,1:]+=x@w['bad']
    probs=a.softmax(1)
    base=probs[:,1:].sum(1)
    out={'base':base,'prior':z.softmax(1)[:,1:].sum(1)}
    for name in LABELS:
        portion=probs[:,0]*(x@w[name]).squeeze(1).sigmoid()
        out['half_'+name]=base+.5*portion
        out['union_'+name]=base+portion
    assert set(out)==set(METHODS)
    assert all(torch.isfinite(s).all() and (s>=0).all() and (s<=1+1.e-12).all() for s in out.values())
    return {k:out[k].numpy() for k in METHODS}


def solve(root,ver,gpu):
    x,c,r=read(root,'formal',ver,gpu)
    source=BASE/'peakAudit125formal.json'
    assert json.loads(source.read_bytes())==r
    net,sha=network(root,100)
    assert FIRST==204800 and len(x)==245760
    # The optimizer receives no held-out row or evaluation feature.
    train={k:c[k][:FIRST].copy() for k in ('y','any','run')}
    h,z=hidden(net,x[:FIRST])
    w,check=fit(h,z,train)
    assert check['bad']['labels'][0]==check['any']['n']==check['run']['n']
    destination=root/'peak125'/('heads'+ver+'.npz')
    if destination.exists():
        with np.load(destination,allow_pickle=False) as f:
            assert sorted(f.files)==sorted(w) and all(np.array_equal(f[k],v.numpy()) for k,v in w.items())
    else:
        with destination.open('xb') as f:
            np.savez(f,**{k:v.numpy() for k,v in w.items()})
    return dict(risk=sha,archive=digest(source),algorithm=digest(Path(__file__)),n=FIRST,
                features=key(x[:FIRST]),penalty=PENALTY,sd_floor=.01,heads=check,
                sha=digest(destination),params={k:key(v) for k,v in w.items()})


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(solve(Path(sys.argv[1]),sys.argv[2],sys.argv[3]),allow_nan=False,sort_keys=True))
