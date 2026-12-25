"""Independent replay of loan histories, including prior use before the measurement window."""
import numpy as np
from stream_order import FULL,POP,FIRST
from refit_check import Replay
from loan_order import NAMES,CHECK,CLOCK,LAST,SPACE

NEST=((1,0),(3,1),(3,0))


class VerifyLoan(Replay):
    names=NAMES

    def __init__(self):
        super().__init__()
        self.tick=0
        self.track=[]
        self.ranks=[]
        self.seen=[set() for _ in range(4)]

    def choose(self,z,age,free,full,cap):
        t=z['t']
        assert CHECK[self.tick]==t
        self.tick+=1
        if t==FIRST:
            self.warm=[x.copy() for x in self.seen]
        fresh=int((age==0).sum())
        assert z['k']==cap==min(fresh,64) and free.shape==(POP,4)
        out=np.zeros_like(free)
        line=np.zeros((4,6),dtype=np.int64)
        pos=np.zeros(POP,dtype=np.int64)
        for j in range(4):
            offer=16 if j==2 else 0 if t%8 else 32 if j in (0,1) else 64
            allowed=min(fresh if j in (1,3) else fresh//2,offer)
            assert z['plan'][j]==offer and z['limits'][j]==allowed
            who=np.flatnonzero(free[:,j]&(age>=8)&(age<=128))
            score=full[who,1]
            idx=np.lexsort((who,-score))
            top=idx[:allowed]
            take=top[score[top]>0.]
            out[who[take],j]=True
            if j==3:
                pos[who[take]]=np.arange(1,len(take)+1)
            for lane in who[take]:
                birth=(int(lane),int(t-age[lane]))
                assert birth not in self.seen[j]
                self.seen[j].add(birth)
            tie=bool(0<allowed<len(idx) and score[idx[allowed-1]]==score[idx[allowed]])
            assert z['eligible'][j]==len(who) and z['ties'][j]==tie
            if t>=FIRST and offer:
                self.eligible[j]+=len(who)
                self.ties[j]+=int(tie)
                self.blocked[j]+=len(top)-len(take)
                self.short[j]+=allowed-len(top)
            line[j,:5]=[offer,offer-allowed,allowed-len(top),len(top)-len(take),len(take)]
        assert self.seen[0]<=self.seen[1]<=self.seen[3]
        if t>=FIRST:
            assert t in CLOCK
            self.track.append(line)
            self.ranks.append(pos[out.any(1)])
        return out

    def predict(self,d,h,w):
        return np.column_stack((d[:,1],h[:,1]*w**2))

    def verify(self,f,quota,count,cursor):
        assert self.tick==len(CHECK) and len(self.track)==len(CLOCK)
        assert f['parts'].shape==(cursor,2,2) and cursor<=SPACE
        detail=np.stack(self.track)
        for n,z in enumerate(f['panels'][-len(CLOCK):]):
            assert z['t']==CLOCK[n]
            idx=z['offset']
            use=z['use'].numpy().astype(np.int64)
            dt=f['steps'][idx:idx+len(use),1].numpy().astype(np.int64)
            detail[n,:,5]=use.T@dt
            ranks=self.ranks[n]
            np.testing.assert_array_equal(ranks>0,use[:,3].astype(bool))
            np.testing.assert_array_equal(np.sort(ranks[ranks>0]),np.arange(1,detail[n,3,4]+1))
        sums=detail.sum(0)
        totals=detail.reshape(4,2,4,6).sum(1)
        assert (detail[:,:,0]==detail[:,:,1:5].sum(2)).all()
        assert (totals[:,:,0]==[32,32,32,64]).all()
        np.testing.assert_array_equal(sums[:,4],count)
        np.testing.assert_array_equal(sums[:,2],self.short)
        np.testing.assert_array_equal(sums[:,3],self.blocked)
        capacity=sums[:,0]-sums[:,1]
        assert (capacity<=quota).all()
        return dict(eligible=self.eligible,blocked=self.blocked,short=self.short,ties=self.ties,
                    capacity=capacity,plan=sums[:,0],space=sums[:,1],usage=detail,ranks=np.concatenate(self.ranks),
                    warm=self.warm,final=self.seen)


def boundaries(q,pool):
    def ids(x):
        return {birth*FULL+int(pool[lane]) for lane,birth in x}
    prior=[ids(x) for x in q.pop('warm')]
    final=[ids(x) for x in q.pop('final')]
    selected=[]
    for i in range(4):
        mask=q['use'][:,i]
        keys=q['id'][mask]
        age=q['age'][mask]
        assert len(keys)==len(np.unique(keys))
        selected.append(dict(zip(keys,age,strict=True)))
        assert prior[i].isdisjoint(keys) and final[i]==prior[i].union(keys)
    moves=[]
    for i,j in NEST:
        assert prior[j]<=prior[i] and final[j]<=final[i]
        a,b=selected[i],selected[j]
        both=a.keys()&b.keys()
        assert all(a[k]<=b[k] for k in both)
        assert b.keys()-a.keys()==b.keys()&prior[i]
        start=len(prior[i]-prior[j])
        end=len(final[i]-final[j])
        left,right=len(a.keys()-b.keys()),len(b.keys()-a.keys())
        assert end-start==left-right
        early=sum(a[k]<b[k] for k in both)
        moves.append([start,end,len(both)-early,early,0,left,right])
    return np.array(moves,dtype=np.int64)


def focus(r,q,j,rec):
    full=int((j.window&j.on_pool).sum())
    actual=int(((j.start>=FIRST)&(j.start<LAST)&j.on_pool).sum())
    assert q['denominator']==full==rec['new']==r['births']
    assert r['focus']==actual and 0<actual<=full
    q['history']=boundaries(q,j.pool)
    rec.update(new=actual,full=full,history=q['history'].tolist())
    q['denominator']=actual
    for i in range(4):
        mask=q['use'][:,i]
        assert int(q['steps'][mask,1].sum())==int(q['usage'][:,i,5].sum())
    return q
