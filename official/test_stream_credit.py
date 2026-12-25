"""Multiple birth times within a segment, shared sources and early terminal destinations."""
from types import SimpleNamespace
import torch
from stream_credit import *
from stream_order import Event


def test():
    # The same source is copied for two rules, on either side of the segment boundary.
    lanes=torch.tensor([3,5])
    age=torch.tensor([40,40])
    when=torch.tensor([376,376])
    active=torch.tensor([True,True])
    stop=torch.zeros(32,FULL,dtype=torch.bool)
    stop[6,5]=True
    stop[26,5]=True
    stop[30,5]=True
    # The storage prefix, including rewards and actions, comes from the source.
    x=torch.arange(32*FULL).reshape(32,FULL).float()
    st=SimpleNamespace(step=32,observations={'x':x.clone()},actions=x.clone(),rewards=x.clone(),dones=stop.clone(),
           values=x.clone(),actions_log_prob=x.clone(),distribution_params=[x.clone(),x.clone()])
    p=Event(376,lanes[:1],lanes[1:],None,age[:1],0,0,[])
    replicate(st,352,p)
    assert torch.equal(st.actions[:24,5],x[:24,3]) and st.dones[:,5].sum()==2
    mass,dt,active=paths(352,when,age,lanes,active,st.dones)
    assert mass.sum(1).tolist()==[32,27] and dt.tolist()==[8,3] and active.tolist()==[True,False]
    assert torch.equal(st.actions[24:,5],x[24:,5])
    for u in st.distribution_params:
        u[24,5]=u[24,3]
    v=torch.zeros_like(x)
    v[:25,3]=(.995*.9)**torch.arange(24,-1,-1)
    assert verify(v,st,352,p)<1.e-6
    stop.zero_()
    stop[11,3]=True
    stop[4,6]=True
    lanes=torch.tensor([3,5,3,6])
    active=torch.cat((active,torch.ones(2,dtype=torch.bool)))
    mask,dt,active=paths(384,torch.tensor([376,376,384,384]),torch.tensor([40,40,48,48]),lanes,active,stop)
    assert mask.sum(1).tolist()==dt.tolist()==[12,0,12,5] and not active.any()
    # A new episode starts late in a roll-out. The previous episode must never enter the prefix.
    assert prefix(384,24,lanes[:1],lanes[1:2],torch.tensor([8]))[0].tolist()==list(range(16,24))
    age=torch.arange(32).long()[:,None].expand(-1,2).clone()
    age[:,1]+=10
    age[4:,0]-=4
    age[9:,0]-=5
    age[20:,1]-=30
    stops=torch.zeros_like(age,dtype=torch.bool)
    stops[[3,8],0]=True
    stops[19,1]=True
    stops[-1,0]=True
    r,j,b,mask,end=reference(352,age,stops)
    assert r.tolist()==[0,4,9,20] and j.tolist()==[0,0,0,1]
    assert b.tolist()==[352,356,361,372] and end.tolist()==[True,True,True,False]
    assert mask.sum(1).tolist()==[4,5,23,12]
    assert int(tracked(352,age).sum())==44
    age=torch.arange(32)[:,None].clone()+1
    age[2:]-=3
    stops=torch.zeros_like(age,dtype=torch.bool)
    stops[1]=True
    r,j,b,mask,end=reference(416,age,stops)
    assert b.tolist()==[415] and mask.sum()==2 and end.all()
    print('376/384 shared source, fresh destination, prefix credit, boundary births and multiple reference starts passed')


if __name__=='__main__':
    torch.set_num_threads(2)
    test()
