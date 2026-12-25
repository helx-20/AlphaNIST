"""Subpaths inside rolling 32-step storage. Physical clones never become candidate lanes."""
import torch
from stream_order import FULL,FIRST,STOP


def prefix(t,local,s,d,ages):
    assert t%32==0 and local in range(0,32,2)
    assert s.shape==d.shape==ages.shape
    delta=torch.arange(local,device=s.device)[:,None]-local
    i,n=torch.where(delta>=-ages[None,:])
    return i,s[n],d[n]


def replicate(st,t,pick):
    i,x,y=prefix(t,pick.tick-t,pick.source,pick.destination,pick.ages)
    assert st.step==32
    if not len(i):
        return
    assert not st.dones[i,x].any()
    for v in (*st.observations.values(),st.actions,st.rewards,st.dones,st.values,
              st.actions_log_prob,*st.distribution_params):
        assert v.shape[:2]==(32,FULL)
        v[i,y]=v[i,x]


def verify(adv,st,t,pick):
    s,d=pick.source,pick.destination
    assert adv.shape==(32,FULL)
    if len(s)==0:
        return 0.
    k=pick.tick-t
    assert 0<=k<32
    for p in st.distribution_params:
        torch.testing.assert_close(p[k,s],p[k,d],rtol=0,atol=1.e-5)
    i,x,y=prefix(t,k,s,d,pick.ages)
    if not len(i):
        return 0.
    assert not st.dones[i,y].any()
    r=adv.double()
    err=(r[i,x]-r[i,y]-(.995*.9)**(k-i).double()*(r[k,x]-r[k,y])).abs()
    assert torch.isfinite(err).all() and err.max()<1.e-5,err.max().item()
    return err.max().item()


def paths(t,when,age,lanes,running,dones):
    """One distinct row per fork time and side. Count through, including, the first terminal step."""
    assert t%32==0 and t>=FIRST
    assert (when<t+32).all() and when.shape==age.shape==lanes.shape==running.shape
    assert running.dtype==dones.dtype==torch.bool and dones.shape==(32,FULL)
    clk=t+torch.arange(32,device=lanes.device)[None,:]
    # A prefix only enters the segment containing the split. Other segments
    # have already bootstrapped using the original continuation.
    low=torch.where(when>=t,(when-age).clamp_min(t),torch.full_like(when,t))
    post=clk>=when[:,None]
    include=running[:,None]&(clk>=low[:,None])
    stop=dones[:,lanes].T&include
    assert not (stop&~post).any()
    prior=(stop.long().cumsum(1)-stop.long())!=0
    mask=include&~prior
    return mask,(mask&post).sum(1),running&~stop.any(1)


def born(t,age):
    assert age.shape[0]==32
    return t+torch.arange(32,device=age.device)[:,None]-age.long()


def tracked(t,age):
    b=born(t,age)
    return (b>=FIRST)&(b<STOP)


def reference(t,age,dones):
    """Return all reference episodes present inside this segment, including repeated resets."""
    assert age.shape==dones.shape and dones.shape[0]==32 and dones.dtype==torch.bool
    b=born(t,age)
    assert ((age[1:]==0)==dones[:-1]).all()
    assert (dones[:-1]|(b[1:]==b[:-1])).all()
    starts=tracked(t,age)&(age==0)
    starts[0]=tracked(t,age)[0]
    row,lane=torch.where(starts)
    birth=b[row,lane]
    mask=b[:,lane].T==birth[:,None]
    final=(mask&dones[:,lane].T).any(1)
    assert torch.equal(mask.sum(1)+row,torch.where(final,(mask&dones[:,lane].T).long().argmax(1)+1,
                                                    torch.full_like(row,32)))
    assert torch.unique(lane[~final]).numel()==int((~final).sum())
    return row,lane,birth,mask,final
