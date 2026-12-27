"""Replay the original 32-step layout from sealed raw rows; padding has exactly zero force."""
import torch
from control_fit import design
from hermite_deriv import coefficients,path_vjp,projections
from variance_tape import WIDTH,FIELDS

PATHS=128
CLOCK=32
FEATURES=427
LABELS=FEATURES+64+8+8+8+1


def slices(tape,twin,paths=PATHS):
    """Order by work only, keeping both sides in one block. No path is split between blocks."""
    step=tape['span']
    start=step.cumsum(0)-step
    phase=tape['rows'][start,-2].long()
    assert step.device.type=='cpu' and ((step>0)&(step<=350)).all()
    assert ((phase>=0)&(phase<CLOCK)).all()
    assert tape['rows'].shape==(int(step.sum()),WIDTH)
    sides=2 if twin else 1
    assert paths%sides==0 and len(step)%sides==0
    pref=tape['prefix'] if twin else torch.zeros_like(step)
    assert pref.shape==phase.shape and ((pref>=0)&(pref<step)).all()
    if twin:
        assert torch.equal(pref[::2],pref[1::2]) and torch.equal(phase[::2],phase[1::2])
    blocks=(step+phase+CLOCK-1)//CLOCK
    order=blocks.view(-1,sides).max(1).values.argsort(descending=True,stable=True)
    for ids in order.split(paths//sides):
        if not len(ids):
            continue
        k=(sides*ids[:,None]+torch.arange(sides)).flatten()
        b=len(k)
        padded=torch.cat((k,k[:1].expand(paths-b)))
        chunks=[]
        for j in range(int(blocks[k].max())):
            loc=torch.arange(j*CLOCK,(j+1)*CLOCK)[None,:]-phase[padded,None]
            keep=(loc>=0)&(loc<step[padded,None])&(torch.arange(paths)[:,None]<b)
            tail=loc>=pref[padded,None]
            sub=torch.where(keep,start[padded,None]+loc,start[padded,None])
            chunks.append((sub,keep,tail))
        assert torch.equal(torch.stack([z[1].sum(1) for z in chunks]).sum(0)[:b],step[k])
        yield ids,k,chunks


def unpack(rows,indices):
    x=rows[indices]
    p,c,a,m,s,v,h,t,adv=x.split(FIELDS,-1)
    return dict(policy=p,perception=c),a,m,s,v.flatten(),h.flatten(),t.flatten(),adv.squeeze(-1)


def inputs(net,obs,v,h,t,m):
    # Exactly the same frozen state map at every step, shared by both branches.
    n=len(v)
    x={k:z.reshape(n,-1) for k,z in obs.items()}
    u=design(net,x,v,h,t,m.reshape(n,8))
    return torch.cat((u[:,1:].float(),x['policy']),1)


@torch.no_grad()
def trajectories(actor,net,rows,chunks,head):
    sums=None
    sd=actor.distribution.std_param
    for loc,valid,tail in chunks:
        obs,a,m,s,v,h,t,adv=unpack(rows,loc.to(rows.device))
        torch._assert_async(((s==sd)&(s>0.)).all(),'changed action scale')
        beta=head(inputs(net,obs,v,h,t,m)) if head is not None else None
        dm,ds=coefficients(a,m,s,adv,valid.to(rows.device),beta=beta,after=tail.to(rows.device))
        g=path_vjp(actor,obs,dm,ds,base_only=head is None)
        if sums is None:
            sums=g
        else:
            for x,y in zip(sums,g,strict=True):
                x.add_(y)
        del g
    assert sums is not None
    return sums


@torch.no_grad()
def labels(actor,net,rows,chunks,y,steps,weight,center):
    """Linear terms include all other actions in this episode. Cross-check with the direct VJP."""
    b=len(steps)
    dev=rows.device
    direction=(y.double()-steps.double()[:,None]*center).float()
    expected=(y.double()*direction).sum(1)
    bound=y.double().norm(dim=1)*direction.double().norm(dim=1)
    energy=(direction.double().square().sum(1)*weight.double().square()).sum()
    n=len(chunks[0][0])
    pad=torch.cat((direction,direction.new_zeros((n-b,direction.size(1)))))
    ww=torch.cat((weight,weight.new_zeros(n-b)))
    cross=torch.zeros(n,dtype=torch.double,device=dev)
    pieces=[]
    for index,valid,_ in chunks:
        obs,a,m,s,v,h,t,adv=unpack(rows,index.to(dev))
        state=inputs(net,obs,v,h,t,m)
        q,u,r=projections(actor,{k:x.flatten(0,1) for k,x in obs.items()},s.flatten(0,1),pad)
        e=((a-m)/s).flatten(0,1)
        row=(-u.double()*e+r.double()*(1.-e.double().square())).sum(1)
        cross+=(row.view_as(adv)*adv*valid.to(dev)).sum(1)
        w2=ww.square()[:,None].expand_as(adv).reshape(-1,1)
        data=torch.cat((state,q.flatten(1),e,u,r,w2),dim=1)
        assert data.shape==(n*CLOCK,LABELS)
        pieces.append(data[valid.to(dev).flatten()])
    gap=(cross[:b]-expected).abs()
    err=torch.where(bound>0.,gap/bound,gap)
    assert not ((bound==0.)&(gap!=0.)).any()
    assert torch.isfinite(err).all() and err.max()<.001,(float(err.max()),int(err.argmax()))
    return torch.cat(pieces),float(energy),float(err.max())


def expected_rows(x):
    assert x.ndim==2 and x.size(1)==LABELS and x.dtype==torch.float32
    state,q,e,u,v,w2=x.split((FEATURES,64,8,8,8,1),1)
    return state,q.reshape(-1,8,8),e,u,v,w2.flatten()


@torch.no_grad()
def inner(y,z,dt,w,centers,scale):
    """Per reference or per pair: V,B,W and the exact double-centering subtraction on two metrics."""
    assert len(y)==len(dt)==len(w)>0 and y.ndim==2 and dt.shape==w.shape
    assert z is None or z.shape==y.shape
    left,right=centers
    assert left.shape==right.shape==scale.shape==y.shape[1:]
    assert left.dtype==right.dtype==scale.dtype==torch.double
    factor=scale.square()
    mid=(left+right)*.5
    half=(left-right).square()*.25
    delta=torch.stack((half.sum(),(half*factor).sum()))
    def dot(k):
        return torch.stack((k.sum(1),(k*factor).sum(1)),1)
    out=[]
    for i in range(0,len(y),12):
        sl=slice(i,i+12)
        step=dt[sl,None].double()
        u=y[sl].double()-step*mid
        adjust=step.square()*delta
        a=dot(u.square())-adjust
        if z is None:
            b=c=torch.zeros_like(a)
        else:
            cv=z[sl].double()
            b=dot(u*cv)
            c=dot(cv.square())
        out.append(torch.stack((a,b,c,adjust),2)*w[sl,None,None].double().square())
    result=torch.cat(out)
    assert torch.isfinite(result).all()
    return result


@torch.no_grad()
def replay(actor,net,tape,weight,expected,centers,scale,*,twin=False,head=None,fit=False,paths=PATHS):
    """Reconstructed V,G must match the original authenticated per-example records."""
    assert not fit or (not twin and head is None)
    assert fit or head is not None
    device=scale.device
    n=len(weight)
    assert len(tape['span'])==(2 if twin else 1)*n and expected.shape==(n,2)
    rows=tape['rows'].to(device)
    out=torch.empty(n,2,4,dtype=torch.double)
    order=torch.zeros(n,dtype=torch.bool)
    data=[]
    energy=error=0.
    for ids,k,chunks in slices(tape,twin,paths):
        assert not order[ids].any()
        order[ids]=True
        g=trajectories(actor,net,rows,chunks,head)
        y=g[0][:len(k)]
        z=None if head is None else g[1][:len(k)]
        w=weight[ids].to(device)
        dt=tape['span'][k].to(device)
        if twin:
            # Full prefix GAE effects remain in y. The predictable prefix control has canceled.
            y=y[::2]-y[1::2]
            z=z[::2]-z[1::2]
            dt=dt[::2]-dt[1::2]
        if fit:
            buf,m,e=labels(actor,net,rows,chunks,y,dt,w,(centers[0]+centers[1])*.5)
            data.append(buf.cpu())
            energy+=m
            error=max(error,e)
        out[ids]=inner(y,z,dt,w,centers,scale).cpu()/(4. if twin else 1.)
        del g,y,z
    assert order.all()
    # The denominator is the nonnegative sum of unsigned terms in the bilinear norm.
    gap=(out[:,:,0]-expected).abs()
    norm=out[:,:,0]+2.*out[:,:,3]
    assert (norm>=0.).all() and not ((norm==0.)&(gap!=0.)).any()
    rel=torch.where(norm>0.,gap/norm,gap)
    peak=float(rel.max()) if n else 0.
    assert peak<.001,('gradient replay',peak)
    meta=dict(paths=len(tape['span']),rows=len(rows),energy=energy,projection=error,replay=peak)
    if fit:
        labels_all=torch.cat(data) if data else torch.empty(0,LABELS)
        assert labels_all.shape==(len(rows),LABELS) and torch.isfinite(labels_all).all()
        return out,meta,labels_all
    return out,meta
