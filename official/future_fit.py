"""Independent regression of a state baseline and an eight-dimensional innovation."""
import numpy as np
import torch
from control_fit import WIDTH, PENALTY, CUTOFF, equations,fit as state_fit, model as state_model


@torch.no_grad()
def moments(x,w,q,r,a,norm,proj,eps):
    """Only the RHS involves the realised standardised innovation or the completed path."""
    result=equations(x,w,q,r,a)
    assert eps.shape==(len(x),8) and proj.shape==norm.shape==w.shape
    assert eps.dtype==norm.dtype==proj.dtype==torch.double
    mass=w.double().square()
    diag=mass*norm
    u=(mass*proj)[:,None]*eps
    torch._assert_async((diag>=0.).all(),'negative trace moment')
    result.update(gram=x.T@(x*diag[:,None]),cross=x.T@u,
                  trace=torch.cat((diag.sum().view(1),u.sum(0),u.abs().sum(0))))
    return result


def solve(normal,cross,trace):
    """Normalise each predictor once and use a common factorisation for eight outputs."""
    p=len(normal)
    assert normal.shape==(p,p) and cross.shape==(p,8) and trace.shape==(17,)
    assert all(np.isfinite(z).all() for z in (normal,cross,trace))
    assert trace[0]>0 and (trace[9:]>=0).all()
    np.testing.assert_allclose(normal[0,0],trace[0],rtol=1.e-10)
    assert (abs(cross[0]-trace[1:9])<=1.e-10*np.maximum(1.,trace[9:])).all()
    np.testing.assert_allclose(normal,normal.T,rtol=1.e-10,atol=1.e-11*trace[0])
    m=(normal+normal.T)*.5/trace[0]
    u=cross/trace[0]
    loc=m[0,1:]
    cov=m[1:,1:]-np.outer(loc,loc)
    var=np.diag(cov)
    assert (var>=-1.e-9*np.maximum(1.,np.diag(m)[1:])).all()
    keep=var>=CUTOFF
    scale=np.sqrt(var[keep])
    z=cov[keep][:,keep]/np.outer(scale,scale)
    z.flat[::len(z)+1]+=PENALTY
    v=(u[1:]-np.outer(loc,u[0]))[keep]/scale[:,None]
    sol=np.linalg.solve(z,v)
    np.testing.assert_allclose(z@sol,v,rtol=1.e-8,atol=1.e-10)
    b=np.zeros((p,8))
    b[1:][keep]=sol/scale[:,None]
    b[0]=u[0]-loc@b[1:]
    assert np.isfinite(b).all()
    loss=np.sum(b*(m@b-2*u),0)+PENALTY*np.sum(sol**2,0)
    expected=-(u[0]**2)-(v*sol).sum(0)
    np.testing.assert_allclose(loss,expected,atol=1.e-10,rtol=1.e-8)
    assert (loss<=-(u[0]**2)+1.e-10).all()
    return dict(rows=p,used=int(1+keep.sum()),constant=u[0].tolist(),loss=loss.tolist(),
                mass=float(trace[0]),ridge=PENALTY,cutoff=CUTOFF,coef=b.tolist())


def merge(rows):
    assert rows
    def pool(keys):
        return [np.sum([z[k].numpy() for z in rows],0,dtype=np.float64) for k in keys]
    b=state_fit(*pool(('normal','rhs','totals')))
    h=solve(*pool(('gram','cross','trace')))
    assert b['rows']==h['rows']==WIDTH
    return dict(state=b,noise=h)


def model(config,device):
    b=state_model(config['state'],device)
    c=config['noise']
    assert c['rows']==WIDTH and c['ridge']==PENALTY and c['cutoff']==CUTOFF
    assert 1<=c['used']<=WIDTH
    h=torch.tensor(c['coef'],dtype=torch.double,device=device)
    assert h.shape==(WIDTH,8) and h.isfinite().all() and not h.requires_grad
    return b,h
