"""Expected displacement of paired diagonal Gaussian commands on a fixed bank of archived inputs."""
import numpy as np
from scipy.special import ndtr


def clipped(x,p,y,q,b):
    """E[(clip(x+pZ)-clip(y+qZ))^2], scalar or broadcast arrays. Both models see the same Z."""
    x,p,y,q,b=np.broadcast_arrays(*[np.asarray(v,dtype=float) for v in (x,p,y,q,b)])
    assert all(np.isfinite(k).all() for k in (x,p,y,q,b))
    assert (p>0).all() and (q>0).all() and (b>0).all()
    u,v=(-b-x)/p,(b-x)/p
    r,s=(-b-y)/q,(b-y)/q
    boundaries=np.sort(np.stack((u,v,r,s)),axis=0)
    cuts=[np.full_like(x,-np.inf),*boundaries,np.full_like(x,np.inf)]
    def pdf(z):
        return np.exp(-.5*z*z)/np.sqrt(2*np.pi)
    total=np.zeros_like(x)
    for a,c in zip(cuts,cuts[1:]):
        # Arbitrary formula at shared breakpoints is harmless on zero-length intervals.
        def affine(mean,sd,left,right):
            intercept=np.where(c<=left,-b,np.where(a>=right,b,mean))
            slope=np.where((a>=left)&(c<=right),sd,0.)
            return intercept,slope
        l,h=affine(x,p,u,v)
        j,k=affine(y,q,r,s)
        t,w=l-j,h-k
        pa,pc=pdf(a),pdf(c)
        mass=np.where(a>=0,ndtr(-a)-ndtr(-c),ndtr(c)-ndtr(a))
        first=pa-pc
        second=mass+np.where(np.isfinite(a),a,0.)*pa-np.where(np.isfinite(c),c,0.)*pc
        total+=t*t*mass+2*t*w*first+w*w*second
    full=(x-y)**2+(p-q)**2
    tol=5.e-12*(1+full+b*b)
    assert (total>=-tol).all() and (total<=full+tol).all() and (total<=4*b*b+tol).all()
    return np.clip(total,0.,full)


def distance(x,p,y,q,scale,b):
    """Squared differences are in units of the starting policy's per-coordinate variance."""
    assert x.shape==y.shape and x.shape[1]==8 and x.ndim==2
    assert p.shape==q.shape==scale.shape==(8,) and b.shape==(7,) and (scale>0).all()
    mean=(((x-y)/scale)**2).mean(0)
    noise=((p-q)/scale)**2
    raw=mean+noise
    actual=raw.copy()
    actual[:7]=(clipped(x[:,:7],p[:7],y[:,:7],q[:7],b)/(scale[:7]**2)).mean(0)
    def avg(s):
        return float(np.sqrt(s.mean()))
    return dict(mean=avg(mean),noise=avg(noise),raw=avg(raw),capped=avg(actual),
                arm=avg(actual[:7]),grip=avg(actual[7:]),
                mean2=mean.tolist(),noise2=noise.tolist(),capped2=actual.tolist())
