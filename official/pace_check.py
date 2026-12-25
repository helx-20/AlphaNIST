"""Audit actual budgets causally from the pre-action scores and natural resets."""
import numpy as np
from stream_order import FULL,POP,FIRST,ROOM
from refit_check import Replay
from pace_order import NAMES,CHECK,CLOCK,LAST


class VerifyPace(Replay):
    names=NAMES

    def __init__(self,index,rank):
        super().__init__()
        self.index=index
        self.rank=rank
        self.tick=0
        self.remaining=0
        self.track=[]
        self.seen=[set() for _ in range(4)]

    def choose(self,z,age,free,full,cap):
        t=z['t']
        assert CHECK[self.tick]==t
        self.tick+=1
        if t==FIRST:
            self.c_before=self.seen[2].copy()
        assert cap==min(int((age==0).sum())//2,32)
        assert z['k']==cap and free.shape==(POP,4)
        # Prior use by B always implies prior use by C.
        assert not (~free[:,1]&free[:,2]).any()
        out=np.zeros_like(free)
        line=np.zeros((4,6),dtype=np.int64)
        for j in range(4):
            if j==1:
                if t%8==0:
                    spent=int(out[:,0].sum())
                    later=spent//2+int(spent%2 and (self.index+self.rank+t//8)%2==0)
                    self.remaining=later
                    offer=spent-later
                elif t%8==4:
                    offer=self.remaining
                    self.remaining=0
                else:
                    offer=0
            else:
                offer=32 if j==0 and not t%8 else 16 if j==2 and not t%4 else 8 if j==3 else 0
            allowed=min(cap,offer)
            assert z['plan'][j]==offer and z['limits'][j]==allowed
            if not offer:
                continue
            who=np.flatnonzero(free[:,j]&(age>=8)&(age<=128))
            score=full[who,1]
            idx=np.lexsort((who,-score))
            top=idx[:allowed]
            take=top[score[top]>0.]
            out[who[take],j]=True
            for lane in who[take]:
                birth=(int(lane),int(t-age[lane]))
                assert birth not in self.seen[j]
                self.seen[j].add(birth)
            if t>=FIRST:
                self.eligible[j]+=len(who)
                self.ties[j]+=int(0<allowed<len(idx) and score[idx[allowed-1]]==score[idx[allowed]])
                self.blocked[j]+=len(top)-len(take)
                self.short[j]+=allowed-len(top)
            line[j,:5]=[offer,offer-allowed,allowed-len(top),len(top)-len(take),len(take)]
        assert self.seen[1]<=self.seen[2]
        if t>=FIRST:
            assert t in CLOCK
            self.track.append(line)
        return out

    def predict(self,d,h,w):
        return np.column_stack((d[:,1],h[:,1]*w**2))

    def verify(self,f,quota,count,cursor):
        assert self.tick==len(CHECK) and self.remaining==0 and len(self.track)==len(CLOCK)
        assert f['parts'].shape==(cursor,2,2) and cursor<=ROOM
        detail=np.stack(self.track)
        for n,z in enumerate(f['panels'][-len(CLOCK):]):
            assert z['t']==CLOCK[n]
            idx=z['offset']
            use=z['use'].numpy().astype(np.int64)
            dt=f['steps'][idx:idx+len(use),1].numpy().astype(np.int64)
            detail[n,:,5]=use.T@dt
        sums=detail.sum(0)
        totals=detail.reshape(4,4,4,6).sum(1)
        assert (detail[:,:,0]==detail[:,:,1:5].sum(2)).all()
        assert (totals[:,0,4]==totals[:,1,0]).all() and (totals[:,0,4]>=totals[:,1,4]).all()
        assert (totals[:,[0,2,3],0]==32).all()
        assert ((detail[:,1,0]<=detail[:,2,0])&(detail[:,1,0]<=16)).all()
        np.testing.assert_array_equal(sums[:,4],count)
        np.testing.assert_array_equal(sums[:,2],self.short)
        np.testing.assert_array_equal(sums[:,3],self.blocked)
        capacity=sums[:,0]-sums[:,1]
        assert (capacity<=quota).all()
        return dict(eligible=self.eligible,blocked=self.blocked,short=self.short,ties=self.ties,
                    capacity=capacity,plan=sums[:,0],space=sums[:,1],usage=detail,c_before=self.c_before)


def left_boundary(q,pool):
    selected=[]
    for i in (1,2):
        mask=q['use'][:,i]
        key=q['id'][mask]
        age=q['age'][mask]
        assert len(key)==len(np.unique(key))
        selected.append(dict(zip(key,age,strict=True)))
    b,c=selected
    before={birth*FULL+int(pool[lane]) for lane,birth in q['c_before']}
    assert c.keys().isdisjoint(before)
    assert b.keys()-c.keys()==b.keys()&before
    assert all(c[k]<=b[k] for k in b.keys()&c.keys())
    return len(b.keys()-c.keys())


def focus(r,q,j,rec):
    full=int((j.window&j.on_pool).sum())
    actual=int(((j.start>=FIRST)&(j.start<LAST)&j.on_pool).sum())
    assert q['denominator']==full==rec['new']==r['births']
    assert r['focus']==actual and 0<actual<=full
    rec.update(new=actual,full=full,c_before=left_boundary(q,j.pool))
    q['denominator']=actual
    for i in range(4):
        mask=q['use'][:,i]
        assert int(q['steps'][mask,1].sum())==int(q['usage'][:,i,5].sum())
    return q
