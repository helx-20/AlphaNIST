"""Independent paired baselines for the half-capacity arm. Record before touching the original sums."""
import torch
from refit_credit import RefitScores
from single_cost import SignedProbe
from stream_credit import paths
from stream_scores import accumulate


def common(t,when,age,lanes,running,dones,half,adv,params):
    """The action at the first terminal tick is eligible. The next action is not."""
    include,_,_=paths(t,when,age,lanes,running,dones)
    assert len(half)*2==len(include) and half.dtype==torch.bool
    assert torch.equal(when[::2],when[1::2])
    clk=t+torch.arange(32,device=lanes.device)
    both=(include[::2]&include[1::2]&half[:,None]&(clk[None,:]>=when[::2,None]))
    pair,step=torch.where(both)
    if not len(pair):
        return None
    lane=lanes.view(-1,2)[pair]
    mu,std=[v[step[:,None],lane].detach() for v in params]
    assert mu.shape==std.shape==(len(pair),2,8) and mu.dtype==std.dtype==torch.float32
    assert torch.equal(std,std[0,0].expand_as(std)) and (std>0).all() and torch.isfinite(std).all()
    elapsed=clk[step]-when[2*pair]
    a=adv[step[:,None],lane].detach()
    assert torch.isfinite(mu).all() and (elapsed>=0).all() and torch.isfinite(a).all()
    d=(((mu[:,0].double()-mu[:,1].double())/std[:,0].double())**2).sum(1)
    group=(elapsed>0).long()*(1+(d>1.).long())
    record=dict(index=pair.cpu(),tick=clk[step].cpu(),group=group.cpu(),mean=mu.cpu(),
                sd=std[0,0].cpu(),raw=a.cpu())
    return pair,step,group,a,record


def opposite(lanes,pair,step,group,a,j):
    chosen=torch.where(group==j)[0]
    unique,inverse=torch.unique(pair[chosen],sorted=True,return_inverse=True)
    sides=lanes.view(-1,2)[unique].flatten()
    c=a.new_zeros(len(unique),2,32)
    c[inverse,:,step[chosen]]=a[chosen].flip(1)
    # Different rule times may reference the same physical row. Keys are per-event and per-side.
    keys=[6*i+2*j+s for i in unique.tolist() for s in (0,1)]
    return sides,c.reshape(len(sides),32),keys


def gram(y,z,duration,w,centers,scale):
    """y and z already sum both branches but do not include the weight. No cross-event products."""
    assert y.ndim==2 and y.shape[0]==len(w) and z.shape==(len(y),3,y.shape[1])
    assert w.shape==duration.shape==(len(y),) and (duration>0).all() and (w>0).all()
    assert len(centers)==2 and centers[0].shape==centers[1].shape==scale.shape==y.shape[1:]
    x=y.double()-duration[:,None].double()*((centers[0]+centers[1])/2)
    h=(centers[0]-centers[1])/2
    # <x-dh,x+dh> = <x,x>-d²<h,h>. The correction applies to XX alone.
    data=torch.cat((x[:,None],z.double()),1)
    def product(u,v):
        p=torch.bmm(u,u.transpose(1,2))
        p[:,0,0]-=duration.double().square()*v.square().sum()
        return (p+p.transpose(1,2))*(w[:,None,None].double().square()/8)
    return torch.stack((product(data,h),product(data*scale,h*scale)),1)


class TwinScores(RefitScores):
    def __init__(self,order,centers,scale):
        super().__init__(order,centers,scale)
        self.half=order.new_empty(0,dtype=torch.bool)
        self.other={}
        self.witness=[]
        self.proofs=[]

    def admit(self,pick,w):
        super().admit(pick,w)
        assert pick.membership.shape==(len(w),4)
        self.half=torch.cat((self.half,pick.membership[:,0]))

    def segment(self,t,actor,st,adv,age,slot,ratio,probe=None):
        assert self.full_backward and (probe is None or probe.full_backward)
        packet=common(t,self.when,self.age,self.lanes,self.running,st.dones[...,0].bool(),
                      self.half,adv,st.distribution_params)
        if packet is not None:
            pair,step,group,a,record=packet
            self.witness.append(record)
            for j in range(3):
                sides,c,keys=opposite(self.lanes,pair,step,group,a,j)
                if not keys:
                    continue
                test=None
                if probe is not None:
                    evidence=probe.evidence
                    if evidence is not None:
                        evidence=evidence.with_name(f'twin-{j}-'+evidence.name)
                    test=SignedProbe(st,probe.seed+50000+1000*j,full_backward=True,evidence=evidence)
                accumulate(actor,st,sides,c,keys,self.other,test,full_backward=True)
                if test is not None:
                    self.proofs.append(dict(t=t,group=j,**test.check(actor,st)))
        super().segment(t,actor,st,adv,age,slot,ratio,probe)

    def result(self):
        ids=torch.where(self.half)[0]
        active=self.length.view(-1,2)[ids].sum(1)
        devices=ids.device
        parts=[]
        for start in range(0,len(ids),4):
            idx=ids[start:start+4]
            selected=idx.tolist()
            zero=torch.zeros_like(self.carry[2*selected[0]])
            assert all(6*i in self.other and 6*i+1 in self.other for i in selected)
            ys=torch.stack([self.carry[2*i+s] for i in selected for s in (0,1)]).to(devices)
            zs=torch.stack([self.other.pop(6*i+e,zero) for i in selected for e in range(6)]).to(devices)
            y=ys.double().view(len(idx),2,-1).sum(1)
            z=zs.double().view(len(idx),3,2,-1).sum(2)
            parts.append(gram(y,z,active[start:start+4],self.weights[idx],self.centers,self.scale).cpu())
            del y,z,ys,zs
        assert not self.other
        matrix=torch.cat(parts) if parts else torch.empty((0,2,4,4),dtype=torch.double)
        assert torch.isfinite(matrix).all()
        self.twin=dict(ids=ids.cpu(),gram=matrix,witness=self.witness,proof=self.proofs)
        return super().result()

    def breakdown(self):
        return dict(**super().breakdown(),twin=self.twin)
