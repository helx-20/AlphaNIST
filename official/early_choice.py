"""Independent pre-action selections at one early age. Sample actions only after making all lists."""
import torch
from cycle_rule import Allocation,FULL,REF,MAX
from cycle_factor import Endpoints,FLAGS

AGES=(8,16,24,32)
RULES=('random','ratio','price','binary','unweighted')
PRICE=89.64052278119091


def columns(w,p,pred):
    assert w.shape==p.shape==(FULL,) and pred.shape==(FULL,2)
    assert pred.dtype==torch.double
    torch._assert_async(((w>0)&(w<2.097)&(p>=0)&(p<=1)).all(),'bad input')
    torch._assert_async((torch.isfinite(pred)&(pred>0)).all(),'bad forecast')
    w2=w.double().square()
    g=pred[:,0]*w2
    d=pred[:,1]
    denom=d.clamp_min(8.)
    var=p.double()*(1.-p.double())
    return torch.stack((g/denom,g-PRICE*d,w2*var/denom,var/denom),1)


def select(order,alive,score,estimate):
    assert order.shape==alive.shape==estimate.shape==(FULL,)
    assert order.dtype==torch.long and alive.dtype==torch.bool
    assert score.shape==(FULL,4) and score.dtype==torch.double
    torch._assert_async((order.sort().values==torch.arange(FULL,device=order.device)).all(),'order')
    torch._assert_async(torch.isfinite(score).all(),'nonfinite')
    pool=order[2*REF:]
    eligible=pool[alive[pool]]
    k=min(MAX,len(eligible))
    ix=score[eligible].argsort(dim=0,stable=True,descending=True)[:k]
    ids=torch.cat((eligible[:k,None],eligible[ix]),1)
    use0=torch.ones_like(ids,dtype=torch.bool)
    use0[:,2]=score[ids[:,2],1]>0.
    src=ids.flatten().unique(sorted=True)
    use=((src[:,None,None]==ids[None])&use0[None]).any(1)
    kept=use.any(1)
    src,use=src[kept],use[kept]
    dst=order[REF:REF+len(src)]
    assert k<=len(src)<=len(RULES)*k<=REF
    torch._assert_async((use.sum(0)==use0.sum(0)).all(),'quota')
    return Allocation(src,dst,use,len(eligible),estimate[src])


def copy_history(st,at,src,dst):
    """Copy only the roll-out storage before the fork, never the physical input for either action."""
    assert at in AGES and at<32 and st.step==32
    assert not torch.any(st.dones[:at,src])
    for x in (*st.observations.values(),st.actions,st.rewards,st.dones,st.values,
              st.actions_log_prob,*st.distribution_params):
        assert x.shape[:2]==(32,FULL)
        x[:at,dst]=x[:at,src]


def gae_check(adv,at,src,dst):
    """Both paths see identical prefix actions, values, rewards and first bootstrap."""
    assert at in AGES and adv.shape==(32,FULL)
    assert len(src)==len(dst)
    if at==32 or not len(src):
        return 0.
    delta=adv[:at+1,src].double()-adv[:at+1,dst].double()
    decay=(.995*.9)**torch.arange(at,0,-1,dtype=torch.double,device=adv.device)
    error=(delta[:-1]-decay[:,None]*delta[-1]).abs()
    assert torch.isfinite(error).all() and error.max()<1.e-5,error.max().item()
    return error.max().item()
