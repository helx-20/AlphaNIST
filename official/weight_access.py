"""Predecision strata and empirical failure-label variance opportunities before age 32."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from early_access import Probe,select,worker,digest,METHODS,TASKS,AGES,TECH
from renew_access import W
BINS=np.array([.1,.2,.4,.8,1.,1.5])
QUANT=[.05,.25,.5,.75,.95]


def sums(w,y,cost,group):
    # For a binary failure indicator Y, F = sum w²Y, S = sum w²(1-Y) in each cell.
    assert np.all((w>0)&(w<2.097)) and np.all(cost>0) and np.all(cost<=350)
    assert y.dtype==bool and np.all(group>=0)
    _,idx=np.unique(group,return_inverse=True)
    f=np.bincount(idx,weights=w*w*y)
    s=np.bincount(idx,weights=w*w*(~y))
    assert np.all(f+s>0)
    gross=(f*s/(2*(f+s))).sum()
    assert gross<=float(np.sum(f))*.5+1.e-8
    return dict(n=len(y),cost=int(cost.sum()),f=float(f.sum()),s=float(s.sum()),failed=int(y.sum()),
                gain=float(gross),cells=len(f),mixed=int(((f>0)&(s>0)).sum()))


def base(w,y,t):
    assert np.all(t>0) and np.all(t<=350)
    z=w*y
    return dict(n=len(z),cost=int(t.sum()),resets_weight=float(w.sum()),fails=float(z.sum()),
                moment=float(z@z),var=float(z.var()),mean=float(z.mean()),rate=float(z.var()/t.mean()))


def forward(data,price):
    w,kind,age,band,phase,y,t,early,birth=data.T
    fit=birth<=64000-350
    judge=birth>=64000
    if not judge.any():
        return None
    assert np.all(birth[fit]+350<=64000) and np.all(phase[judge]>=2)
    # Fit from past observations only. An unseen cell backs off to the coarser estimate.
    coarse=kind.astype(int)*4+band.astype(int)
    fine=(coarse*8+age.astype(int)%8)*7+np.searchsorted(BINS,w,side='right')
    g=np.zeros(len(coarse),int)
    pred=np.zeros(judge.sum())
    level=np.full(len(pred),-1,np.int8)
    u=w*w
    for i,key in enumerate((g,coarse,fine)):
        size=int(key.max())+1
        z=key[judge]
        num=np.bincount(key[fit],weights=(u*(y>0))[fit],minlength=size)[z]
        tot=np.bincount(key[fit],weights=u[fit],minlength=size)[z]
        use=tot>0
        level[use]=i
        pred[use]=num[use]/tot[use]
    if not np.any(fit):
        return None
    assert (level>=0).all() and (pred>=0).all() and (pred<=1.).all()
    estimate=float((u[judge]*((y[judge]>0)-pred)**2).sum()*.5)
    cost=int(t[judge].sum())
    return dict(train=int(fit.sum()),test=int(judge.sum()),levels=np.bincount(level,minlength=3).tolist(),
                cost=cost,estimate=estimate,opportunity=price*cost)


def summary(data,price,test_price):
    w,kind,age,band,phase,y,t,early,birth=data.T
    flag=y>0
    j=np.searchsorted(BINS,w,side='right')
    simple=kind.astype(int)*4+band.astype(int)
    key=(((simple*8+age.astype(int)%8)*4+phase.astype(int))*7+j)
    out=sums(w,flag,t,key)
    out.update(forward=forward(data,test_price),coarse=sums(w,flag,t,simple)['gain'],
               cutoff=int((w<.4).sum()),by32=int(early.sum()),avg=float(w.mean()),
               percentiles=np.quantile(w,QUANT).tolist(),hist=np.bincount(j,minlength=7).tolist(),
               total_per_step=float(out['gain']/out['cost']),opportunity=price*out['cost'])
    assert out['coarse']>=out['gain']-1.e-8
    return out


class Batch(Probe):
    def start(self,*args):
        super().start(*args)
        use=self.keep
        new=use&(self.birth>=64000)
        self.late=base(self.w[new].astype(float),self.y[new]>0,self.dur[new]) if new.any() else None
        self.parts=[[[] for _ in range(3)] for _ in AGES]
        self.stats=base(self.w[use].astype(float),self.y[use]>0,self.dur[use])

    def add(self,t,q,b,stop,ids,z,k,original,fresh):
        young=np.flatnonzero((b>=8)&(b<32)&(stop[q]>=t))
        cap=min(20,fresh//2)
        for j,age in enumerate(AGES):
            a=young[(b[young]>=age)&(b[young]<age+8)]
            r=q[a]
            for m,x in enumerate((z[a],z[a]/(self.w[r].astype(float)**2),self.initial[r])):
                ix=select(x,np.arange(len(r)),cap)
                u=r[ix]
                u=u[self.keep[u]]
                if len(u):
                    self.parts[j][m].append(np.column_stack([self.w[u],self.task[u],t-self.birth[u],
                        self.band[u],self.birth[u]//32000,self.y[u],self.dur[u]-(t-self.birth[u]),
                        (self.y[u]==1)&(self.dur[u]<=32),self.birth[u]]))

    def finish(self,split):
        self.parts=[[np.concatenate(v) for v in a] for a in self.parts]

def run(folder,n):
    assert n in (36,4000)
    refs=Path(f'earlyAccess{n}.json')
    panel=json.loads(refs.read_bytes())
    old=Path(f'renewAccess{n}.json')
    assert digest(old)==panel['access']
    past=json.loads(old.read_bytes())
    results={}
    for name,g in panel['groups'].items():
        stem=METHODS[name]+f'S74U{n}'
        f=Path(stem+'.json')
        assert digest(f)==g['train']
        d=json.loads(f.read_bytes())
        parts=[]
        base_rows=[]
        late=[]
        for r,prior in zip(d['ranks'],past['groups'][name]['ranks'],strict=True):
            ob=Batch()
            assert worker(folder/'target20'/'search'/stem,r,'tree',n,ob)==prior
            parts.append(ob.parts)
            base_rows.append(ob.stats)
            if ob.late:late.append(ob.late)
            del ob
        basis={k:sum(t[k] for t in base_rows) for k in ['n','cost','fails','moment','resets_weight']}
        price=(basis['moment']-basis['fails']**2/basis['n'])/basis['cost']
        assert price>0
        future={k:sum(t[k] for t in late) for k in basis}
        new=(future['moment']-future['fails']**2/future['n'])/future['cost'] if late else None
        assert (new is not None)==(n==4000)
        ref=np.array(g['young'])
        grid=[]
        for j,age in enumerate(AGES):
            comparisons=[]
            for m in range(3):
                rows=np.vstack([p[j][m] for p in parts])
                assert np.all((rows[:,2]>=age)&(rows[:,2]<age+8))
                live=rows[:,3]==3
                def part(a,level):
                    out=summary(a,price,new)
                    n0,h0,_=level[0]
                    n1,h1,_=level[1]
                    assert out['n']==n0 and out['by32']==h0
                    np.testing.assert_allclose([a[:,0].sum(),a[:,0]@a[:,7]],[n1,h1],rtol=1.e-10,atol=1.e-9)
                    return out
                v=ref[j,m+1].sum(1)
                comparisons.append(dict(all=part(rows,v.sum(1)),
                      high=part(rows[live],v[:,3]) if live.any() else None,
                      remainder=part(rows[~live],v[:,:3].sum(1)) if not live.all() else None))
            grid.append(comparisons)
        results[name]=dict(late=future,late_rate=new,basis=basis,rate=price,grid=grid,by_rank=base_rows)
    return dict(updates=n,prior=digest(refs),ages=AGES,methods=TECH[1:],breaks=BINS.tolist(),
                quantiles=QUANT,groups=results)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))
