"""Predictable score controls. X is unweighted and both sides use w squared."""
import numpy as np
import torch

WIDTH=278
PENALTY=.01
CUTOFF=1.e-12


@torch.no_grad()
def design(net,obs,value,age,step,mean):
    """No realisations from this step. Mean, value, and the entire output are detached."""
    from fork_head import representation
    n=len(value)
    assert value.shape==age.shape==step.shape==(n,) and mean.shape==(n,8)
    assert obs['policy'].shape==(n,150) and obs['perception'].shape==(n,2304)
    torch._assert_async(((age>=0)&(age<350)&(step>=0)&(step<32)).all(),'control time')
    x=torch.cat((obs['policy'],obs['perception'].reshape(n,768,3)[:,::16].flatten(1)),1)
    h=representation(net,x,value,age)
    a=age.double()/350.
    h[:,-5]=a
    h[:,-4]=a.square()
    d=(32.-step.double())/32.
    result=torch.cat((torch.ones_like(d[:,None]),h,d[:,None],d.square()[:,None],mean.detach().double()),1)
    assert result.shape==(n,WIDTH) and not result.requires_grad
    torch._assert_async(torch.isfinite(result).all(),'control features')
    return result


@torch.no_grad()
def equations(x,weight,norm,projected,adv):
    """An observation's projected label contains the other steps of its own episode."""
    assert x.ndim==2 and x.dtype==torch.double
    n=len(x)
    assert all(y.shape==(n,) for y in (weight,norm,projected,adv))
    w=weight.double()
    torch._assert_async(((w>0)&(norm>=0.)&(x[:,0]==1)).all(),'control signs')
    d=norm.double()*w.square()
    u=projected.double()*w.square()
    m=x.T@(d[:,None]*x)
    return dict(normal=m,rhs=x.T@u,totals=torch.stack((
        w.new_tensor(n),w.sum(),w@adv.double(),d.sum(),u.sum(),
        d@adv.double(),d@adv.double().square(),u.abs().sum())))


def fit(normal,rhs,totals):
    m=np.asarray(normal,dtype=np.float64)
    u=np.asarray(rhs,dtype=np.float64)
    q=np.asarray(totals,dtype=np.float64)
    p=len(u)
    assert m.shape==(p,p) and u.shape==(p,) and q.shape==(8,) and p>=2
    assert np.isfinite(m).all() and np.isfinite(u).all() and np.isfinite(q).all()
    assert q[0]>0. and int(q[0])==q[0] and q[1]>0. and q[3]>0.
    np.testing.assert_allclose([m[0,0],u[0]],q[3:5],rtol=1.e-11,atol=1.e-11*max(1.,q[7]))
    np.testing.assert_allclose(m,m.T,rtol=1.e-10,atol=m[0,0]*1.e-11)
    m=(m+m.T)*.5/m[0,0]
    v=u/q[3]
    loc=m[0,1:].copy()
    cov=m[1:,1:]-np.outer(loc,loc)
    var=cov.diagonal()
    assert (var>=-1.e-9*np.maximum(1.,m.diagonal()[1:])).all()
    keep=var>=CUTOFF
    scale=np.sqrt(var[keep])
    gram=cov[keep][:,keep]/np.outer(scale,scale)
    gram.flat[::len(scale)+1]+=PENALTY
    h=(v[1:]-loc*v[0])[keep]/scale
    w=np.linalg.solve(gram,h)
    np.testing.assert_allclose(gram@w,h,rtol=1.e-8,atol=1.e-10)
    out=np.zeros(p)
    out[1:][keep]=w/scale
    out[0]=v[0]-loc@out[1:]
    assert np.isfinite(out).all()
    k=float(v[0])
    constant=-k*k
    objective=float(out@m@out-2.*(out@v)+PENALTY*(w@w))
    tolerance=1.e-9*max(1.,abs(objective),abs(constant),abs(h@w))
    assert abs(objective-(constant-h@w))<=tolerance and objective<=constant+tolerance
    return dict(steps=int(q[0]),rows=p,used=int(1+keep.sum()),weighted=float(q[2]/q[1]),
                constant=k,one_step=float(q[5]/q[3]),ridge=PENALTY,cutoff=CUTOFF,
                constant_loss=constant,loss=objective,beta=out.tolist())


def merge(rows):
    assert rows
    data=[np.sum([z[k].numpy() for z in rows],0) for k in ('normal','rhs','totals')]
    assert data[0].shape==(WIDTH,WIDTH)
    return fit(*data)


def model(config,device):
    assert config['rows']==WIDTH and 1<=config['used']<=WIDTH
    assert config['cutoff']==CUTOFF and config['ridge']==PENALTY
    beta=torch.tensor(config['beta'],dtype=torch.double,device=device)
    assert beta.shape==(WIDTH,) and torch.isfinite(beta).all() and not beta.requires_grad
    return beta
