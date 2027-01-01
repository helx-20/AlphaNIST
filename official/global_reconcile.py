"""Reconcile the full-pool coverage, terminal multiplicities and caps in the global sampler."""
import torch

N=4096*32
W=4096
T=32


def failures(cov,inputs,u,ranks):
    assert ranks in (2,4)
    d=2*ranks
    roots,slots,ends,w,v,r=inputs
    assert cov['fields']==['index','root','slot','safety','weight','normalized_weight','draw_multiplicity']
    assert cov['loss'] and cov['ticks']==T*u and cov['n']==W
    h=cov['rows']
    assert h.shape==(int(v[:,2].sum()),7) and torch.isfinite(h).all()
    ix,root,slot,safe=h[:,:4].long().T.contiguous()
    assert torch.equal(h[:,:4],h[:,:4].long()) and (ix.diff()>0).all()
    assert ((safe==0)|(safe==1)).all() and safe.sum()==v[:,3].sum()
    assert torch.equal(torch.bincount(slot,minlength=len(v)),v[:,2])
    assert torch.equal(torch.bincount(slot[safe.bool()],minlength=len(v)),v[:,3])
    key=ix.remainder(W)*(T*u+1)+ix//W
    pos=torch.searchsorted(ends.remainder(W)*(T*u+1)+ends//W,key)
    assert torch.equal(ix,ends[pos]) and torch.equal(roots[pos],root) and torch.equal(slots[pos],slot)
    z=h[:,6]
    assert (z==z.long()).all() and ((z>=1)&(z<=20)).all()
    assert torch.equal(h[:,4],w[slot].double()) and (h[:,5]>0).all()
    restored=z*h[:,5].float().double()*(d/20.)
    assert ((restored-h[:,4]).abs()<=1.e-7*h[:,4]).all()
    torch.testing.assert_close(h[:,5].double()*z*d/20,h[:,4].double(),rtol=1.e-12,atol=1.e-14)
    c=cov['step_draws']
    assert c.shape==(u,3) and (c[:,1]==N*20//d).all() and (c[:,0]==N).all() and (c[:,2]<=N).all()
    r.update(failure_multiplicity=torch.bincount(z.long(),minlength=21)[1:].tolist(),
        failure_draws=int(z.sum()),unique_rows=int(c[:,0].sum()),repeated_rows=int(c[:,2].sum()),
        weighted_failures=float(h[:,4].sum()),sampled_weighted_failures=float(restored.sum()))
    return r


def measures(doc,cov,u,ranks):
    assert doc['tick']==32*u and doc['ranks']==ranks and ranks in (2,4)
    x=doc['stats']
    assert x.shape==(u,75) and x.dtype==torch.float64 and torch.isfinite(x).all()
    h,q,e,m=x[:,:20],x[:,20:40],x[:,40:60],x[:,60:73]
    assert (x[:,:74]>=0).all()
    assert (m[:,0]<=m[:,1]+1.e-14).all() and (m[:,5]<1.e-17).all()
    assert (m[:,11]<=m[:,12]*(1+1.e-12)+1.e-290).all()
    assert (x[:,73]<=2.e-7).all() and ((x[:,74]>=0)&(x[:,74]<20)&(x[:,74]==x[:,74].long())).all()
    assert torch.equal(x[:,:40],x[:,:40].long()) and (q<=h).all()
    col=torch.arange(1,21,dtype=x.dtype)
    assert (h.sum(1)==N).all() and ((h*col).sum(1)==N*20//(2*ranks)).all()
    assert torch.equal(cov['step_draws'][:,2],N-h[:,0])
    ix=cov['rows'][:,0].long()//N
    z=cov['rows'][:,6].long()
    expected=torch.bincount(ix*20+z-1,minlength=u*20).view(u,20)
    assert torch.equal(expected,q) and (e[h==0]==0.).all()
    torch.testing.assert_close(e.sum(1),m[:,7],rtol=1.e-9,atol=1.e-9)
    torch.testing.assert_close(e[:,19],m[:,8],rtol=1.e-9,atol=1.e-9)
    assert torch.equal(m[:,9],h[:,19])
    torch.testing.assert_close(e.sum(1)*(2*ranks-1)/(N*(N-1)),m[:,1],rtol=1.e-9,atol=1.e-10)
    proxy=(e*(20/col-1)).sum(1)/N**2
    torch.testing.assert_close(proxy,m[:,10],rtol=1.e-9,atol=1.e-10)
    return x


def totals(rows):
    r=len(rows)
    assert r in (2,4) and all(x.shape==rows[0].shape for x in rows)
    raw=torch.stack(rows)
    x=raw.sum(0)
    n=x.shape[0]
    acc=x[:,:60].sum(0)
    c=x[:,60:73]/(r*r)
    assert (c[:,0]>0).all()
    v=c.mean(0)
    return dict(ranks=r,updates=n,rollout_rows=r*N,batch_rows=65536,
                uses=acc[:20].long().tolist(),failures=acc[20:40].long().tolist(),energy=acc[40:60].tolist(),
                uniform_bracket=v[:2].tolist(),upper=v[2:7].tolist(),proxy=float(v[10]),
                always_rows=float(v[9]*r/N),always_energy=float(v[8]/v[7]),
                reduction_lower=float(1-v[2]/v[0]),error_max=float(raw[:,:,73].max()),
                shifts=torch.bincount(raw[:,:,74].flatten().long(),minlength=20).tolist(),
                blocks=[dict(start=j+1,end=min(j+100,n),reference=c[j:j+100,:2].mean(0).tolist(),
                    bound=c[j:j+100,2:7].mean(0).tolist()) for j in range(0,n,100)])
