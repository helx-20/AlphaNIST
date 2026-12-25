"""Aligned credit for short episodes, repeated reference births and cross-segment forks."""
import torch
from cycle_rollout import DIM
from cycle_expand import transformed
from cycle_rule import centered
from single_cost import wide_paths
from stream_credit import paths,reference
from stream_order import FIRST,STOP,REF,ROOM,FULL


def totals(y,dt,w,centers,scale):
    if not len(y):
        return torch.empty(0,2,dtype=torch.double)
    raw=centered(y,dt,w,*centers)
    adam=transformed(y,dt,w,*centers,scale)
    out=torch.stack((raw,adam),1)
    assert torch.isfinite(out).all()
    return out.cpu()


def accumulate(actor,st,lanes,coeff,keys,carry,probe=None,*,full_backward=False):
    """Each virtual row is unique. Keep full 32-step rows for the independent signed check."""
    assert len(keys)==len(lanes)==len(set(keys)) and coeff.shape==(len(lanes),32)
    assert probe is None or probe.full_backward==full_backward,'inconsistent reverse mode'
    device=lanes.device
    for j in range(0,len(lanes),128):
        ids=lanes[j:j+128]
        c=coeff[j:j+128]
        path=ids[:,None].expand(-1,32)
        if full_backward:
            z=wide_paths(actor,st,path,c,full_backward=True)
        else:
            z=wide_paths(actor,st,path,c)
        assert z.shape==(len(ids),DIM) and z.dtype==torch.float32
        torch._assert_async(torch.isfinite(z).all(),'bad path score')
        if probe is not None:
            probe.accumulate(path,c,z)
        # A checkpoint of the running sum on the host avoids reserving several GiB
        # for dormant GPU rows. No downsampling, rounding or normalisation here.
        for key,v in zip(keys[j:j+128],z.cpu().unbind(),strict=True):
            if key in carry:
                carry[key].add_(v)
            else:
                carry[key]=v.clone()
        del z


class Scores:
    full_backward=False

    def __init__(self,order,centers,scale):
        self.ref=order[:REF]
        self.centers=centers
        self.scale=scale
        self.when=order.new_empty(0)
        self.age=self.lanes=self.length=self.when
        self.running=self.when.bool()
        self.weights=torch.empty(0,dtype=torch.float32,device=order.device)
        self.carry={}
        self.baseline=[]

    def admit(self,pick,w):
        n=len(pick.source)
        assert w.shape==(n,) and w.dtype==torch.float32
        assert pick.tick>=FIRST and len(pick.destination)==n
        pair=torch.stack((pick.source,pick.destination),1).flatten()
        self.when=torch.cat((self.when,pair.new_full((2*n,),pick.tick)))
        self.age=torch.cat((self.age,pick.ages.repeat_interleave(2)))
        self.lanes=torch.cat((self.lanes,pair))
        self.length=torch.cat((self.length,pair.new_zeros(2*n)))
        self.running=torch.cat((self.running,pair.new_ones(2*n,dtype=torch.bool)))
        self.weights=torch.cat((self.weights,w))
        assert len(self.ref) in (128,REF,640)
        assert len(self.lanes)==len(self.weights)*2<=2*(ROOM+REF-len(self.ref))

    def segment(self,t,actor,st,adv,age,slot,ratio,probe=None):
        assert t>=FIRST and t%32==0 and adv.shape==slot.shape==age.shape==(32,FULL)
        done=st.dones[...,0].bool()
        row,loc,b,mask,end=reference(t,age[:,self.ref],done[:,self.ref])
        lane=self.ref[loc]
        issued=slot[row,lane]
        assert (slot[:,lane].T[mask]==issued[:,None].expand_as(mask)[mask]).all()
        keys=[FULL*int(start)+int(j) for start,j in zip(b.tolist(),lane.tolist(),strict=True)]
        assert {k for k in self.carry if k>=FULL}=={key for key,start in zip(keys,b.tolist(),strict=True) if start<t}
        live=torch.where(self.running)[0]
        prefix,delta,self.running=paths(t,self.when,self.age,self.lanes,self.running,done)
        self.length+=delta
        sides,support,labels=self.active_rows(t,live,prefix)
        ids=torch.cat((lane,sides))
        coeff=adv[:,ids].T*torch.cat((mask,support))
        accumulate(actor,st,ids,coeff,keys+labels,self.carry,probe,full_backward=self.full_backward)
        final=torch.where(end)[0]
        for block in final.split(24):
            if not len(block):
                continue
            # The first row can continue an older birth. t+row is its first step here.
            span=t+row[block]+mask[block].sum(1)-b[block]
            assert ((span>0)&(span<=350)).all()
            w=ratio[issued[block].long()]
            y=self.consume([keys[j] for j in block.tolist()],b[block],span,w)
            v=totals(y,span,w,self.centers,self.scale)
            self.baseline.append(dict(birth=b[block].cpu(),lane=lane[block].cpu(),slot=issued[block].cpu(),
                                      steps=span.cpu(),weight=w.cpu(),values=v))
            del y

    def consume(self,keys,birth,span,w):
        return torch.stack([self.carry.pop(key) for key in keys]).to(span.device)

    def active_rows(self,t,live,prefix):
        return self.lanes[live],prefix[live],live.tolist()

    def audit_part(self,j,delta,dt,w):
        """Optional per-source contribution analysis on a bounded packet."""

    def result(self):
        assert not self.running.any()
        n=len(self.weights)
        assert set(self.carry)==set(range(2*n))
        assert ((self.length>0)&(self.length+self.age<=350)).all()
        duration=self.length.view(-1,2)
        values=[]
        for j in range(0,n,12):
            ids=range(j,min(j+12,n))
            y=torch.stack([self.carry.pop(2*i)-self.carry.pop(2*i+1) for i in ids]).to(duration.device)
            span=duration[j:j+12]
            dt=span[:,0]-span[:,1]
            w=self.weights[j:j+12]
            values.append(totals(y,dt,w,self.centers,self.scale)/4.)
            self.audit_part(j,y,dt,w)
        assert not self.carry
        # A zero-birth batch must stay in the sample even if its own reference ratio is undefined.
        ref={k:torch.cat([r[k] for r in self.baseline]) if self.baseline else torch.empty(0,dtype=v)
             for k,v in [('birth',torch.long),('lane',torch.long),('slot',torch.long),
                         ('steps',torch.long),('weight',torch.float32),('values',torch.double)]}
        ref['values']=ref['values'].reshape(-1,2)
        gain=torch.cat(values) if values else torch.empty(0,2,dtype=torch.double)
        return ref,duration.cpu(),gain
