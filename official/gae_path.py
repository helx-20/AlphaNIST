"""Reuse every recorded transition; never cross an episode or a 32-row GAE segment."""
import torch
from hermite_deriv import coefficients,path_vjp
from hermite_path import slices,unpack,inner,PATHS,CLOCK
from gae_stats import LAM

RHO=.995*.9


def operators(device):
    assert LAM==(.9,.5,0.) and CLOCK==32
    q=torch.arange(CLOCK,device=device)
    lag=q[None,:]-q[:,None]
    # A(x) = (I-xN)^(-1)(I-rho*N) A(rho), where N shifts forward,
    # with zeros after the end of this single contiguous valid segment.
    def single(x):
        mat=(lag==0).double()
        return mat+(lag>0).double()*(x-RHO)*x**((lag-1).clamp_min(0).double())
    return torch.stack([single(.995*l) for l in LAM])


def transform(adv,valid,mat):
    assert adv.shape==valid.shape and valid.dtype==torch.bool and adv.shape[1]==CLOCK
    assert mat.shape==(3,CLOCK,CLOCK) and mat.dtype==torch.double
    z=(adv.double()*valid)@mat.transpose(-1,-2)
    return z.to(adv.dtype)*valid[None]


@torch.no_grad()
def vectors(actor,rows,chunks,mat):
    accum=None
    raw=actor.distribution.std_param
    for loc,keep,_ in chunks:
        obs,a,m,s,_,_,_,adv=unpack(rows,loc.to(rows.device))
        valid=keep.to(rows.device)
        torch._assert_async(((raw==s)&(s>0.)).all(),'changed action scale')
        alt=transform(adv,valid,mat)
        torch._assert_async((alt[0]==adv*valid).all(),'changed reference')
        terms=[coefficients(a,m,s,v,valid) for v in alt.unbind()]
        old=path_vjp(actor,obs,*terms[0],base_only=True)
        short=path_vjp(actor,obs,*(torch.cat(pair,1) for pair in zip(*terms[1:],strict=True)))
        step=old+short
        if accum is None:
            accum=step
        else:
            for u,v in zip(accum,step,strict=True):
                u.add_(v)
        del old,short,step
    assert accum is not None
    return accum


@torch.no_grad()
def block(actor,tape,w,expected,reference,scale,centers=None,*,paths=PATHS):
    """A block is a single card here. The two cards are combined before inference."""
    dev=scale.device
    p=len(scale)
    mat=operators(dev)
    n=len(w)
    assert tape['span'].shape==w.shape==(n,) and n>0 and expected.shape==(n,2)
    assert bool((w>0.).all()) and torch.isfinite(w).all()
    assert 'prefix' not in tape or not tape['prefix'].any()
    if centers is not None:
        assert centers.shape==(2,3,p) and centers.dtype==torch.double
    y=torch.zeros(3,p,device=dev,dtype=torch.double)
    noise=torch.zeros(2,3,device=dev,dtype=torch.double)
    rows=tape['rows'].to(dev)
    steps=tape['span']
    seen=torch.zeros(n,dtype=torch.bool)
    full=torch.empty(n,2,2,dtype=torch.double)
    for ids,k,chunks in slices(tape,False,paths):
        assert torch.equal(ids,k) and not seen[k].any()
        seen[k]=True
        a=w[k].to(dev).double()
        dt=steps[k].to(dev)
        grad=vectors(actor,rows,chunks,mat)
        for j,g in enumerate(grad):
            value=g[:len(k)]
            for l in range(0,len(k),12):
                sl=slice(l,l+12)
                y[j]+=(a[sl,None]*value[sl].double()).sum(0)
            if j==0:
                check=inner(value,None,dt,a,reference,scale)
                full[k]=check[:,:,[0,3]].cpu()
            if centers is not None:
                part=inner(value,None,dt,a,centers[:,j],scale)
                noise[:,j]+=part[:,:,0].sum(0)
        del value,g,grad
    assert seen.all() and torch.isfinite(y).all() and torch.isfinite(noise).all()
    gap=(full[:,:,0]-expected).abs()
    magnitude=full[:,:,0]+2*full[:,:,1]
    assert (magnitude>=0.).all() and not ((magnitude==0.)&(gap!=0.)).any()
    err=torch.where(magnitude>0.,gap/magnitude,gap)
    assert err.max()<.001,float(err.max())
    return dict(count=n,steps=int(steps.sum()),mass=float((steps*w.double()).sum()),
                gap=float(err.max()),variance=noise.cpu().tolist(),raw=expected.sum(0).tolist()),y.cpu()
