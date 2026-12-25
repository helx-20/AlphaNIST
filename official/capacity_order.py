"""Nested cumulative nominations under four different caps on one common lane population."""
import hashlib
import json
import math
from pathlib import Path
import torch
from stream_order import Stream,Event,FULL,FIRST,CHECK,ROOM,REF
from refit_order import NAMES as SOURCES

NAMES=('cap4','cap8','cap16','cap32')
LIMITS=(4,8,16,32)
PARENT='f3467e158e79ff3df5007d1a64d64eda5eb5d32793a7481ca5a5e8d3e4e56785'
MODEL='963cd61807e8b127db8cb97ae65e4ce056afeaadab942fdc6bb02a918a11b0fd'
FORMAL=(('First',15100),('Second',15196),('Third',15292))
PILOT=15910


def decide_source(r):
    assert tuple(r['arms'])==SOURCES and r['count']==288 and r['mode']=='formal'
    assert r['decision']==MODEL and r['version']==PARENT and r['trial'] and len(r['records'])==576
    assert [(q['index'],q['rank']) for q in r['records']]==[(i,j) for i in range(13100,13388) for j in range(2)]
    s=r['stats']
    assert s['seed']==7621124 and s['family']==11 and s['reps']==10000
    assert not s['invalid'] and isinstance(s['viable'],list),'indeterminate trial or invalid denominator'
    expected={u+'_minus_'+v for i,u in enumerate(SOURCES) for v in ('none',*SOURCES[:i])}|{'interaction'}
    raw,adam=[s['scales'][m] for m in ('raw','adam')]
    for d in (raw,adam):
        assert d['defined'] and d['invalid']==0 and set(d['differences'])==expected
        assert d['base']>0. and math.isfinite(d['base'])
        assert len(d['degenerate'])==11 and not any(d['degenerate'])
        for x in d['differences'].values():
            lo,hi=x['joint']
            assert math.isfinite(lo) and math.isfinite(hi) and lo<=hi
    ok=[]
    for k in SOURCES[1:]:
        keys=[k+'_minus_'+other for other in ('none','old32')]
        if (all(raw['differences'][t]['joint'][1]<0. for t in keys) and
                not any(adam['differences'][t]['joint'][0]>0. for t in keys)):
            ok.append(k)
    best=min(ok,key=lambda k:(raw['differences'][k+'_minus_old32']['joint'][1],SOURCES.index(k))) if ok else None
    assert s['viable']==ok and s['best']==best
    return best or SOURCES[0]


def bind(path,expected):
    data=Path(path).read_bytes()
    assert hashlib.sha256(data).hexdigest()==expected
    return decide_source(json.loads(data))


def parameters(name):
    i=SOURCES.index(name)
    return i//2,(8 if i%2 else 32)


class CapacityOrder(Stream):
    def __init__(self,order,index,rank,early,*,source):
        # Stream's early arg is specific to an earlier experiment. Keep the age explicitly here.
        super().__init__(order,index,rank,0)
        self.column,self.low=parameters(source)
        assert self.low==early
        self.methods=NAMES

    def choose(self,t,age,z):
        assert self.i<len(CHECK) and t==CHECK[self.i]
        assert age.shape==(FULL,) and z.shape==(FULL,2) and z.dtype==torch.double
        pool=self.pool
        a=age[pool].long()
        y=z[pool,self.column]
        assert (a>=0).all() and (a<=min(349,t)).all() and torch.isfinite(y).all()
        birth=t-a
        assert (self.last[pool]<=birth[:,None]).all()
        free=self.last[pool]!=birth[:,None]
        assert not (free[:,1:]&~free[:,:-1]).any()
        fresh=int((a==0).sum())
        keep=torch.zeros_like(free)
        allowed,ties=[],[]
        ranked=y.argsort(descending=True,stable=True)
        active=(a>=self.low)&(a<=128)
        for j,limit in enumerate(LIMITS):
            k=min(limit,fresh//2)
            eligible=active&free[:,j]
            cand=ranked[eligible[ranked]]
            top=cand[:k]
            keep[top[y[top]>0.],j]=True
            allowed.append(len(cand))
            ties.append(bool(0<k<len(cand) and y[cand[k-1]]==y[cand[k]]))
        self.diag=dict(allowed=allowed,tied=ties)
        self.last[pool]=torch.where(keep,birth[:,None],self.last[pool])
        now=self.last[pool]==birth[:,None]
        assert not (now[:,:-1]&~now[:,1:]).any()
        any_rule=keep.any(1)
        s=pool[any_rule]
        taken=keep.sum(0).tolist()
        assert all(n<=min(k,fresh//2) for n,k in zip(taken,LIMITS)) and len(s)<=sum(taken)
        upper=min(max(LIMITS),fresh//2)
        count=len(s) if t>=FIRST else 0
        d=self.order[REF+self.cursor:REF+self.cursor+count]
        self.cursor+=count
        self.i+=1
        assert self.cursor<=480<=ROOM
        return Event(t,s,d,keep[any_rule],a[any_rule],fresh,upper,taken)
