"""Return the continuation of retained lanes to their prefixes with inverse survival."""
import torch

from fork_returns import ForkReturns

CORRECTED = {'retainbroad':(8,50),'retainmean':(8,100)}
COLS = ('tick','lane','prefix_length','tail_advantage')
TOTALS = ('old_var','new_var','delta_sq','delta_abs','changed','normalized_sq',
          'normalized_abs','flips','old_mean','new_mean','max_abs')


class SurvivorReturns(ForkReturns):
    """Change only the term that crosses a 3-of-4 draw within a rollout."""
    def __init__(self,alg,period=8):
        assert period==8
        super().__init__(alg,period)
        self.survivors={}
        self.records=[]
        self.stats=[]

    def record(self,tick,plan):
        super().record(tick,plan)
        local=tick%32
        if not local or not len(plan.src):
            return
        assert plan.keep.shape==(len(plan.dst),3)
        # The split audit checks eligibility, disjointness and post-draw weights.
        self.survivors[local]=plan.keep

    def pool(self,step,advantage):
        super().pool(step,advantage)
        st=self.alg.storage
        keep=self.survivors.pop(step)
        ix=keep.flatten()
        # Back to the preceding terminal or the start of the current rollout.
        active=st.dones[:step,ix,0]==0
        selected=active.flip(0).int().cumprod(0).flip(0).bool()
        torch._assert_async(selected[-1].all(),'prior trajectory was not live')
        torch._assert_async(~(self.footprint[:step,ix,0]&selected).any(),'overlapping prefixes')
        self.footprint[:step,ix,0]|=selected
        tail=advantage[ix,0]
        tick=torch.full_like(ix,32*self.rollouts+step)
        self.records.append(torch.stack((tick,ix,selected.sum(0),tail),1).float().view(-1,3,len(COLS)))
        # returns[step] is already stored. Only earlier targets see this factor.
        # The draw omits one member uniformly. A retained lane becomes weight 4/3
        # and cannot join another split or draw before its next actual reset.
        advantage[ix,0]=tail*(4./3.)

    @torch.inference_mode()
    def estimate(self,final):
        st=self.alg.storage
        # Identical last value and draws. Compute the original recursion for audit
        # only. Do not call the critic twice or consume extra policy random draws.
        ref=ForkReturns(self.alg,self.period)
        ref.edges=self.edges.copy()
        ref.estimate(final)
        before=st.returns-st.values
        original=st.advantages
        self.footprint=torch.zeros_like(before,dtype=torch.bool)
        super().estimate(final)
        assert not self.survivors
        after=st.returns-st.values
        delta=after.double()-before.double()
        torch._assert_async(((delta==0)|self.footprint).all(),'changed a non-prefix target')
        scaled=st.advantages.double()-original.double()
        self.stats.append(torch.stack((before.double().var(),after.double().var(),
            delta.square().sum(),delta.abs().sum(),(delta!=0).sum(),
            scaled.square().sum(),scaled.abs().sum(),(st.advantages*original<0).sum(),
            before.double().mean(),after.double().mean(),delta.abs().max())))
        self.footprint=None

    def data(self):
        assert not self.edges and not self.survivors and len(self.stats)==self.rollouts
        table=torch.cat(self.records).cpu() if self.records else torch.empty((0,3,len(COLS)))
        assert table.shape==(self.copies,3,len(COLS))
        return dict(fields=list(COLS),metrics=list(TOTALS),rows=table,
                    updates=torch.stack(self.stats).cpu(),gamma=self.alg.gamma,lam=self.alg.lam)


def check(data,rows,n,updates):
    """Reconstruct every per-rollout raw change norm from ages and tail advantages."""
    import numpy as np
    assert data['fields']==list(COLS) and data['metrics']==list(TOTALS)
    assert data['gamma']==.995 and data['lam']==.9
    rho=data['gamma']*data['lam']
    stats=data['updates'].numpy()
    assert stats.dtype==np.float64 and stats.shape==(updates,len(TOTALS)) and np.isfinite(stats).all()
    assert (stats[:,:8]>=0).all() and (stats[:,10]>=0).all()
    assert (stats[:,[4,7]]%1==0).all() and (stats[:,7]<=n*32).all()
    t=rows[:,0].astype(np.int64)
    copies=rows[:,7].astype(np.int64)
    raw=data['rows'].numpy()
    assert raw.dtype==np.float32 and raw.shape==(int(copies[t%32!=0].sum()),3,len(COLS))
    assert len(raw)>0 and np.isfinite(raw).all() and (raw[:,:,:3]%1==0).all()
    ticks,lanes,length=[raw[:,:,i].astype(np.int64) for i in range(3)]
    assert np.all(ticks==ticks[:,0:1])
    # Each rollout contributes entries in reverse order, from the backward pass.
    mask=t%32!=0
    order=np.argsort((t[mask]//32)*32-(t[mask]%32),kind='stable')
    expected=np.repeat(t[mask][order],copies[mask][order])
    np.testing.assert_array_equal(ticks[:,0],expected)
    assert (lanes>=0).all() and (lanes<n).all() and ((length>0)&(length<=ticks%32)).all()
    ends=(ticks+lanes*(32*updates)).ravel()
    by_end=ends.argsort()
    # In the same lane, a later prefix starts strictly after the earlier draw
    # action. That action may itself have been terminal.
    ordered=ends[by_end]
    assert (np.diff(ordered)>length.ravel()[by_end[1:]]).all()
    tail=raw[:,:,3].astype(np.float64)
    def sums(v):
        return np.bincount((ticks//32).ravel(),weights=v.ravel(),minlength=updates)
    def decay(k):
        return np.cumsum((rho**k)**np.arange(1,25))[length-1]
    possible=sums(length)
    assert (stats[:,4]<=possible).all() and (possible<=n*32).all()
    for k in (1,2):
        expected=sums((abs(tail)/3)**k*decay(k))
        np.testing.assert_allclose(stats[:,4-k],expected,atol=2.e-5,rtol=2.e-5)
    maximum=np.zeros(updates,dtype=np.float64)
    np.maximum.at(maximum,(ticks//32).ravel(),abs(tail).ravel()*rho/3)
    np.testing.assert_allclose(stats[:,10],maximum,atol=2.e-6,rtol=2.e-5)
    # Both metrics use sums formed in float64 on the original worker.
    for square,total,size in [(stats[:,2],stats[:,3],stats[:,4]),(stats[:,5],stats[:,6],n*32)]:
        assert np.all(square<=total**2*(1+1.e-12))
        assert np.all(total**2<=square*size*(1+1.e-12))
        np.testing.assert_array_equal(square==0,total==0)
    np.testing.assert_array_equal(stats[:,2]==0,stats[:,4]==0)
    np.testing.assert_array_equal(stats[:,2]==0,stats[:,10]==0)
    assert np.all(stats[:,10]**2<=stats[:,2]*(1+1.e-12))
    assert np.all(stats[:,2]<=stats[:,3]*stats[:,10]*(1+1.e-12))
    assert np.allclose((stats[:,9]-stats[:,8])*n*32,sums(tail/3*decay(1)),atol=2.e-5,rtol=2.e-5)
    # The two sample variances and the squared raw differences determine
    # the standardized distance independently, up to float32 normalization.
    count=n*32
    sd=np.sqrt(stats[:,:2])
    expected=(stats[:,2]-count*(stats[:,9]-stats[:,8])**2
              -(count-1)*(sd[:,0]-sd[:,1])**2)
    denom=(sd+1.e-8).prod(1)
    # Additional term when the stabilizing constant is nonzero.
    stable=sd/(sd+1.e-8)
    np.testing.assert_allclose(stats[:,5],expected/denom+(count-1)*(stable[:,0]-stable[:,1])**2,
                               rtol=1.e-4,atol=1.e-5)
    # Conditional draw error for fixed potential tail advantages, estimated
    # from three observed members. These are proxies, not PPO gradient errors.
    mean_square=float((tail**2).mean())
    variance=float(tail.var(1,ddof=1).mean())
    total=n*32*updates
    result=dict(draws=len(raw),survivors=3*len(raw),prefixes=int(possible.sum()),
        changed=int(stats[:,4].sum()),flips=int(stats[:,7].sum()),steps=total,
        old_var=float(stats[:,0].mean()),new_var=float(stats[:,1].mean()),
        raw_rms=float(np.sqrt(stats[:,2].sum()/total)),
        standardized_rms=float(np.sqrt(stats[:,5].sum()/total)),
        mean_abs=float(stats[:,3].sum()/total),standardized_abs=float(stats[:,6].sum()/total),
        max_abs=float(stats[:,10].max()),single_lane_mse=[mean_square/4,mean_square/3],
        quartet_sum_mse=[mean_square,4*variance/3])
    return result
