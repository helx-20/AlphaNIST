"""Verify nested histories independently, including pre-window choices."""
import numpy as np
from refit_check import Replay as PriceReplay
from capacity_order import NAMES,LIMITS,parameters
from stream_order import FIRST,FULL,CLOCK,CHECK,POP


class Replay(PriceReplay):
    names=NAMES

    def __init__(self,source,pool):
        super().__init__()
        self.col,self.low=parameters(source)
        self.pool=np.asarray(pool)
        assert len(pool)==POP and (np.diff(self.pool)>0).all()
        self.seen=[{} for _ in LIMITS]
        self.capacity=np.zeros(len(LIMITS),dtype=np.int64)
        self.n=0

    def choose(self,z,age,free,full,cap):
        t=z['t']
        assert t==CHECK[self.n]
        self.n+=1
        assert not (free[:,1:]&~free[:,:-1]).any()
        out=np.zeros_like(free)
        keys=(t-age)*FULL+self.pool
        assert cap==min(LIMITS[-1],int(sum(age==0))//2)
        for i,k in enumerate(LIMITS):
            lim=min(k,cap)
            which=np.flatnonzero(free[:,i]&(age>=self.low)&(age<=128))
            y=full[which,self.col]
            assert np.isfinite(y).all()
            rank=np.lexsort((self.pool[which],-y))
            top=rank[:lim]
            positive=top[y[top]>0.]
            ids=which[positive]
            out[ids,i]=True
            assert len(which)==z['allowed'][i]
            tie=bool(0<lim<len(rank) and y[rank[lim-1]]==y[rank[lim]])
            assert z['tied'][i]==tie
            for key in keys[ids]:
                assert key not in self.seen[i]
                self.seen[i][key]=t
            if t>=FIRST:
                self.capacity[i]+=lim
                self.eligible[i]+=len(which)
                self.short[i]+=lim-len(top)
                self.blocked[i]+=len(top)-len(ids)
                self.ties[i]+=tie
        cumulative=(~free)|out
        assert not (cumulative[:,:-1]&~cumulative[:,1:]).any()
        for i in range(3):
            assert all(self.seen[i+1][key]<=t for key in keys[out[:,i]])
        return out

    def verify(self,f,quota,count,cursor):
        assert self.n==len(CHECK) and self.capacity[-1]==quota
        assert f['parts'].shape==(cursor,2,2) and cursor<=sum(LIMITS)*len(CLOCK)
        np.testing.assert_array_equal(np.array(count)+self.short+self.blocked,self.capacity)
        warm=np.zeros((4,4),dtype=int)
        for i,a in enumerate(self.seen):
            assert sum(t>=FIRST for t in a.values())==count[i]
            for j in range(i+1,4):
                b=self.seen[j]
                assert a.keys()<=b.keys() and all(b[k]<=a[k] for k in a)
                warm[i,j]=sum(t>=FIRST and b[k]<FIRST for k,t in a.items())
        return dict(eligible=self.eligible,blocked=self.blocked,short=self.short,
                    ties=self.ties,capacity=self.capacity,warm=warm)
