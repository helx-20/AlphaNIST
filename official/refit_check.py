"""Replay the four counterfactual nominations directly from the authenticated reset stream."""
import numpy as np
import torch
from refit_head import scores,PRICE
from refit_order import NAMES
from stream_order import FULL,POP,FIRST


class Replay:
    names=NAMES
    layout=((32,0),(8,0),(32,1),(8,1))

    def __init__(self):
        self.eligible=np.zeros(4,dtype=np.int64)
        self.ties=np.zeros(4,dtype=np.int64)
        self.blocked=np.zeros(4,dtype=np.int64)
        self.short=np.zeros(4,dtype=np.int64)

    def forecast(self,z,pool,age,w,head,audit):
        p=z['pred'].numpy()
        assert p.shape==(FULL,2,2) and np.isfinite(p).all()
        h,d=p[pool,:,0],p[pool,:,1]
        assert h.shape==d.shape==(POP,2) and (h>0.).all() and (d>=1.).all() and (d<=350.).all()
        full=self.validate(z,pool,h,d,w)
        gap=0.
        if audit:
            assert z['x'].shape==(FULL,294) and z['value'].shape==(FULL,)
            # Numeric perturbations are measured here. Only the original scores determine the picks.
            pred,_=scores(*head,z['x'][pool],z['value'][pool],torch.from_numpy(age),torch.from_numpy(w))
            gap=float((pred.log()-z['pred'][pool].log()).abs().max())
            assert np.isfinite(gap) and gap<.1,gap
        return h,d,full,gap

    def validate(self,z,pool,h,d,w):
        full=z['scores'].numpy()
        assert full.shape==(FULL,2) and np.isfinite(full).all()
        np.testing.assert_allclose(h*w[:,None]**2-PRICE*d,full[pool],rtol=2.e-12,atol=1.e-7)
        return full

    def choose(self,z,age,free,full,cap):
        chosen=np.zeros_like(free)
        for i,(low,j) in enumerate(self.layout):
            allow=np.flatnonzero(free[:,i]&(age>=low)&(age<=128))
            x=full[allow,j]
            order=np.argsort(-x,kind='stable')
            count=min(len(order),cap)
            top=order[:count]
            pos=top[x[top]>0.]
            chosen[allow[pos],i]=True
            assert len(allow)==z['allowed'][i]
            tie=bool(0<cap<len(order) and x[order[cap-1]]==x[order[cap]])
            assert tie==z['tied'][i]
            if z['t']>=FIRST:
                self.eligible[i]+=len(allow)
                self.ties[i]+=int(tie)
                self.blocked[i]+=count-len(pos)
                self.short[i]+=cap-count
        return chosen

    def predict(self,d,h,w):
        return np.stack((d,h*w[:,None]**2),2)

    def credit(self,f,t,cursor,k,gain):
        a=f['parts'][cursor:cursor+k].numpy()
        assert a.shape==(k,2,2) and np.isfinite(a).all() and (a[:,:,1]>=0.).all()
        if t%32==0:
            assert not a[:,:,1].any()
            np.testing.assert_allclose(a[:,:,0],gain,rtol=1.e-12,atol=1.e-8)
        cross=gain-a.sum(2)
        return dict(phase=np.full(k,t%32),parts=np.concatenate((a,cross[:,:,None]),axis=2))

    def verify(self,f,quota,count,cursor):
        assert f['parts'].shape==(cursor,2,2)
        np.testing.assert_array_equal(np.asarray(count)+self.blocked+self.short,np.full(4,quota))
        return dict(blocked=self.blocked,short=self.short,ties=self.ties,eligible=self.eligible)
