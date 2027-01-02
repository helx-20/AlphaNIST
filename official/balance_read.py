"""Read-only reconstruction of log-scale derivatives of the clipped policy and entropy terms."""
import torch


def records(doc,u,beta):
    z=doc['balance']
    assert z.shape==(u,20,7,8) and z.dtype==torch.float64
    assert doc['coef']==beta and torch.isfinite(z).all()
    x=doc['stats']
    active=z[:,:,6]
    assert ((active==0)|(active==1)).all()
    assert (z[:,:,5]>0).all()
    assert torch.all(z[:,:,5][active>0]==(z[:,:,4].float()*.4).double()[active>0])
    assert not (z[:,:,:4].abs()*(1-active[:,:,None,:])).any()
    assert torch.allclose(z[:,:,1],x[:,7,None,None]*active,atol=1.e-12,rtol=1.e-11)
    assert (z[:,:,3]>=0).all()
    valid=active.all(1)
    assert torch.allclose(z[:,:,3].mean(1)[valid],x[:,10,None].expand_as(valid)[valid],atol=1.e-12,rtol=1.e-11)
    return z


def summarize(z,b):
    def section(t):
        u=t[:,:,:4].mean((0,1))
        return dict(policy=u[0].tolist(),entropy=u[1].tolist(),applied_policy=u[2].tolist(),
                    applied_entropy=u[3].tolist(),assigned=(u[0]-b*u[1]).tolist(),
                    applied=(u[2]-b*u[3]).tolist(),active=t[:,:,6].mean((0,1)).tolist())
    return dict(positions=len(z)*z.size(1),first=section(z[:,:1]),all=section(z),
                scale_start=z[0,0,5].tolist(),scale_last_before=z[-1,-1,5].tolist())


def aggregate(rows,coef):
    a,b=rows
    assert a.shape==b.shape and torch.equal(a[:,:,4:],b[:,:,4:])
    z=.5*(a+b)
    return dict(coefficient=coef,initial=summarize(z[:1,:1],coef),whole=summarize(z,coef),
                windows=[summarize(z[i:i+200],coef) for i in range(0,len(z),200)])
