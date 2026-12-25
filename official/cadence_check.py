"""Use original GPU predictions to reconstruct each slate, independent of the live chooser."""
import numpy as np
import torch
from fork_head import forecast
from refit_check import Replay
from stream_order import FULL,POP,FIRST,PENALTY
from cadence_order import NAMES,CLOCK


class VerifyCadence(Replay):
    names=NAMES

    def __init__(self):
        super().__init__()
        self.filled=np.zeros(4,dtype=np.int64)
        self.possible=self.filled.copy()
        self.ms=np.zeros(4)
        self.clocks=[]

    def forecast(self,z,pool,age,w,head,audit):
        p=z['pred'].numpy()
        assert p.shape==(FULL,2) and np.isfinite(p).all()
        h,d=p[pool].T
        assert h.shape==d.shape==(POP,) and (h>0.).all() and (d>=1.).all() and (d<=350.).all()
        full=z['scores'].numpy()
        assert full.shape==(FULL,2) and np.isfinite(full).all()
        g=h*w**2
        np.testing.assert_allclose(np.c_[g/np.maximum(8.,d),g-PENALTY*d],full[pool],rtol=2.e-12,atol=1.e-7)
        assert np.isfinite(z['score_ms']) and z['score_ms']>0.
        gap=0.
        if audit:
            assert z['x'].shape==(FULL,294) and z['value'].shape==(FULL,)
            original=forecast(head,z['x'][pool],z['value'][pool],torch.from_numpy(age))
            gap=float((original.log()-z['pred'][pool].log()).abs().max())
            assert np.isfinite(gap) and gap<.1,gap
        return h,d,full,gap

    def choose(self,z,age,free,full,cap):
        chosen=np.zeros_like(free)
        t=z['t']
        assert 2<=t<416 and t%2==0
        check=np.array([t%8==0,t%8==4,t%4==0,True])
        want=check*np.array([16,16,8,4])
        limits=np.minimum(want,int((age==0).sum())//2)
        np.testing.assert_array_equal(limits,z['limits'])
        assert limits.max()<=cap
        if t>=FIRST:
            self.clocks.append(t)
            self.filled+=limits
            self.possible+=want
            self.ms+=check*z['score_ms']
        for i in np.flatnonzero(check):
            k=limits[i]
            allow=np.flatnonzero(free[:,i]&(age>=32)&(age<=128))
            x=full[allow,1]
            order=np.lexsort((allow,-x))
            top=order[:k]
            pos=top[x[top]>0.]
            chosen[allow[pos],i]=True
            if t>=FIRST:
                self.eligible[i]+=len(allow)
                self.ties[i]+=int(0<k<len(order) and x[order[k-1]]==x[order[k]])
                self.blocked[i]+=len(top)-len(pos)
                self.short[i]+=k-len(top)
        return chosen

    def predict(self,d,h,w):
        return np.column_stack((d,h*w**2))

    def verify(self,f,quota,count,cursor):
        assert f['parts'].shape==(cursor,2,2)
        assert tuple(self.clocks)==CLOCK and (self.filled<=quota).all()
        np.testing.assert_array_equal(self.possible,[128]*4)
        np.testing.assert_array_equal(np.asarray(count)+self.blocked+self.short,self.filled)
        return dict(blocked=self.blocked,short=self.short,ties=self.ties,eligible=self.eligible,
                    capacity=self.filled,ms=self.ms)
