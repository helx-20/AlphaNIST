"""Independent reset/clone replay and iid L2 draw reconciliation. Never use realized weights as a denominator."""
import torch

T,W,S,R=32,4096,262144,2
N=W*T
P=3840


def segment_map(doc,a,s,u,w,fork,trace):
    cells=doc['slots']['cells'].long()
    nr=len(a)
    limit=T*u
    clock0=(a%W)*(limit+1)+a//W
    order=clock0.argsort()
    clock=clock0[order]
    assert clock[0]==0 and clock[-1]<(limit+1)*W and (clock.diff()>0).all()
    origin=a
    half=torch.zeros(W,u+1,dtype=torch.bool)
    detail={}
    if fork is not None:
        assert (fork['period'],fork['width'],fork['primary'])==(T,W,P)
        f=fork['rows']
        assert f.shape==(u-1,W-P,9) and torch.isfinite(f).all()
        assert torch.equal(f[:,:,:5],f[:,:,:5].long()) and torch.equal(f[:,:,7:],f[:,:,7:].long())
        src,dst,task,ident,age=f[:,:,:5].long().unbind(-1)
        assert (src>=0).all() and (src<P).all() and (age>0).all() and (age<350).all()
        assert torch.equal(dst.sort(1).values,torch.arange(P,W).expand_as(dst))
        assert src.sort(1).values.diff(dim=1).min()>0
        seg=torch.arange(1,u)[:,None]
        half[src,seg]=True
        half[dst,seg]=True
        assert (half[:,1:u].sum(0)==2*(W-P)).all()
        at=seg*T
        source=order[torch.searchsorted(clock,src*(limit+1)+at,right=True)-1]
        other=order[torch.searchsorted(clock,dst*(limit+1)+at,right=True)-1]
        assert torch.equal(a[source]%W,src) and torch.equal(s[source],ident)
        assert torch.equal(at-a[source]//W,age) and torch.equal(cells[ident]%5,task)
        # Before a copy the destination may have come from an earlier copy.
        assert (f[:,:,5]>=0).all() and (f[:,:,5]<=1.00001).all()
        assert torch.equal(f[:,:,6],w[ident].double())
        for col,lanes in ((7,src),(8,dst)):
            def count(t):
                return torch.searchsorted(clock,lanes*(limit+1)+t,right=True)
            assert torch.equal(count(at+T)-count(at),f[:,:,col].long())
        origin=torch.cat((a,a[source].flatten()))
        s=torch.cat((s,ident.flatten()))
        clock0=torch.cat((clock0,(dst*(limit+1)+at).flatten()))
        # A real auto-reset at the same tick precedes an overwrite. It contributes zero steps.
        order=clock0.argsort(stable=True)
        clock=clock0[order]
        dpos=torch.where(order>=nr)[0]
        assert torch.equal(cells[s[order[dpos-1]]]%5,cells[s[order[dpos]]]%5)
        detail=dict(copies=src.numel(),mean_risk=float(f[:,:,5].mean()),mean_age=float(f[:,:,4].mean()),
            one_reset_only=int(((f[:,:,7]>0)^(f[:,:,8]>0)).sum()),neither_reset=int((f[:,:,7:].sum(2)==0).sum()),
            both_reset=int((f[:,:,7:].min(2).values>0).sum()),same_tick_reset=int((clock.diff()==0).sum()))
    del clock0
    lane=clock//(limit+1)
    start=clock%(limit+1)
    assert torch.equal(lane.unique(),torch.arange(W))
    stop=torch.cat((clock[1:],clock.new_tensor([(limit+1)*W])))
    complete=(stop//(limit+1)==lane)
    complete[:-1]&=(order[1:]<nr)
    complete[-1]=False
    end=stop.minimum((lane+1)*(limit+1)-1)-lane*(limit+1)
    del stop
    span=end-start
    assert (span>=0).all() and (span<=350).all() and (span[complete]>0).all()
    assert span.sum()==N*u and complete.sum()==nr-W
    ids=s[order]
    stats=doc['slots']['counts']
    assert stats.shape==(3,S,8) and (stats>=0).all() and not stats[2].any()
    v=stats.sum(0)
    for i,j in ((1,0),(2,1),(3,2),(4,3),(5,6),(6,4),(6,7),(7,2)):
        assert (v[:,i]<=v[:,j]).all()
    assert torch.equal(v[:,0],torch.zeros(S,dtype=torch.long).scatter_add_(0,ids,span))
    assert torch.equal(v[:,1],torch.bincount(ids[complete],minlength=S))
    base=half.cumsum(1,dtype=torch.int32)-half.int()
    def pref(t):
        return T*base[lane,t//T]+half[lane,t//T]*(t%T)
    duration=pref(end)-pref(start)
    assert (duration>=0).all() and (duration<=span).all()
    assert torch.equal(stats[0,:,0],torch.zeros(S,dtype=torch.long).scatter_add_(0,ids,duration))
    assert torch.equal(half.sum(0)[:u]*T,torch.full((u,),2*(W-P)*T).index_fill_(0,torch.tensor([0]),0) if fork is not None else torch.zeros(u,dtype=torch.long))
    assert trace.shape==(limit,6) and torch.isfinite(trace).all()
    for power,j in ((1,4),(2,5)):
        rep=(w[ids].double().pow(power)*(span-duration+duration.double()*.5**power)).sum()
        torch.testing.assert_close(trace[:,j].sum(),rep,rtol=1.e-10,atol=2.e-8)
    ix=lane[complete]+W*(end[complete]-1)
    branched=half[ix%W,ix//N]
    assert torch.equal(stats[0,:,1],torch.bincount(ids[complete][branched],minlength=S))
    return origin[order[complete]],ids[complete],ix,branched,v,detail


def failures(cov,inputs,u,ranks):
    roots,slots,ends,half,w,v,r=inputs
    assert ranks==2 and cov['fields']==['index','root','slot','safety','weight','cumulative_loss_weight','draw_multiplicity']
    assert cov['loss'] and cov['ticks']==T*u and cov['n']==W
    h=cov['rows']
    assert h.shape==(int(v[:,2].sum()),7) and torch.isfinite(h).all()
    ix,root,slot,safe=h[:,:4].long().T.contiguous()
    assert torch.equal(h[:,:4],h[:,:4].long()) and (ix.diff()>0).all()
    assert ((safe==0)|(safe==1)).all() and safe.sum()==v[:,3].sum()
    assert torch.equal(torch.bincount(slot,minlength=len(v)),v[:,2])
    assert torch.equal(torch.bincount(slot[safe.bool()],minlength=len(v)),v[:,3])
    def key(i):return (i%W)*(T*u+1)+i//W
    pos=torch.searchsorted(key(ends),key(ix))
    assert torch.equal(ix,ends[pos]) and torch.equal(roots[pos],root) and torch.equal(slots[pos],slot)
    z=h[:,6]
    assert (z==z.long()).all() and (z>=0).all()
    truth=w[slot].double()*torch.where(half[pos],.5,1.)
    assert torch.equal(h[:,4],truth) and torch.equal(h[:,5]>0,z>0)
    assert (h[:,5]>=0).all()
    # The sum of actually applied weights is random, unlike its conditional expectation.
    expected=truth*5
    if r['fork']:
        expected*=torch.where(ix>=N,expected.new_tensor(W/P),1.)
    c=cov['step_draws']
    assert c.shape==(u,3) and (c[:,1]==5*N).all() and ((c[:,0]>0)&(c[:,0]<=N)).all() and (c[:,2]<=c[:,0]).all()
    r.update(failure_seen=int((z>0).sum()),failure_draws=int(z.sum()),unique_rows=int(c[:,0].sum()),
             repeated_rows=int(c[:,2].sum()),weighted_failure_seen=float(h[:,5].sum()),
             expected_failure_paid=float(expected.sum()),failure_in_halves=int(half[pos].sum()))
    return r


def measures(doc,cov,u,ranks):
    x=doc['stats']
    assert doc['tick']==u*T and doc['ranks']==ranks==2 and not doc['probe']
    assert x.shape==(u,16) and torch.isfinite(x).all()
    assert (x[:,2]<=x[:,1]*(1.+1.e-10)).all() and (x[:,1]<=x[:,0]*(1.+1.e-10)).all()
    assert (x[:,3]-1.).abs().max()<1.e-12 and x[:,13].min()>=.0999
    assert (x[:,6]-x[:,7]).abs().max()<2.e-7 and x[:,12].max()<1.e-6
    assert torch.equal(x[:,15],cov['step_draws'][:,0].double()/N)
    return x


def totals(rows):
    x=torch.cat(rows)
    def summarize(a):
        return dict(uniform_moment=float(a[:,0].mean()),weighted_moment=float(a[:,1].mean()),
                 weighted_ratio=float(a[:,1].sum()/a[:,0].sum()),ideal_ratio=float(a[:,2].sum()/a[:,0].sum()),
                 target_mass=float(a[:,7].mean()),realized_mass=float(a[:,10].mean()),paid_square=float(a[:,11].mean()),
                 inverse_max_error=float(a[:,12].max()),proposal_min_relative=float(a[:,13].min()),
                 proposal_max_relative=float(a[:,14].max()),distinct_share=float(a[:,15].mean()))
    return dict(all=summarize(x),windows=[summarize(torch.cat([r[j:j+1000] for r in rows])) for j in range(0,len(rows[0]),1000)])
