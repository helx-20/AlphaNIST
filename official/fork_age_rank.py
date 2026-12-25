"""Evaluate time-respecting proposal policies restricted to their actual nomination support."""
from dataclasses import dataclass
import numpy as np
from fork_age_source import PRICE,TIME

AREAS=('common','four')
RULES=('old','one','age')
EDGES=np.array([32,64])
SELECTED=(0,1,2,3,4,5,6)


def category(x):
    return np.searchsorted(EDGES,x,side='right')


@dataclass
class Frame:
    t:int
    k:int
    v:np.ndarray

    def __post_init__(self):
        rows=self.v
        assert self.t in TIME and isinstance(self.k,int) and 0<=self.k<=16
        assert rows.ndim==2 and rows.shape[1]==10 and len(rows)<=4*self.k
        assert np.isfinite(rows).all() and (np.diff(rows[:,0])>0).all()
        a=rows[:,:4]
        assert np.array_equal(a,a.astype(int))
        s,h,as_is,common=a.T.astype(int)
        assert ((s>=0)&(s<4096)&(h>=8)&(h<=min(self.t,128))).all()
        assert ((0<=as_is)&(as_is<=common)&(common<=1)).all()
        assert (rows[:,4:6]>0).all()
        np.testing.assert_allclose(rows[:,4]-PRICE*rows[:,5],rows[:,6],rtol=2.e-12,atol=1.e-7)
        if self.t>=352:
            assert ((rows[:,7]>=1)&(rows[:,7]+h<=350)).all()
        else:
            assert not rows[:,7:].any()
        self.lane=s
        self.origin=self.t-h
        self.ids=self.origin*4096+s
        self.held=as_is.astype(bool)
        self.common=common.astype(bool)
        self.age=category(h)
        self.obs=rows[:,7:]
        self.past=rows[:,SELECTED]
        self.size=len(rows)

    def ranked(self):
        active=np.flatnonzero(self.held)
        order=active[np.argsort(-self.past[active,6],kind='stable')]
        assert len(order)<=self.k and (self.past[order,6]>0).all()
        return order


def batches(tape):
    x=tape['x']
    clocks=tape['clocks']
    n=len(clocks)
    assert x.ndim==2 and x.shape[1]==10 and clocks.shape==(n,len(TIME),2)
    assert np.issubdtype(clocks.dtype,np.integer) and (clocks>=0).all()
    assert int(clocks[:,:,0].sum())==len(x)
    end=0
    for card in clocks:
        fs=[]
        for t,(size,k) in zip(TIME,card,strict=True):
            fs.append(Frame(t,int(k),x[end:end+size]))
            end+=size
        yield fs
    assert end==len(x)


def factors(rows):
    assert rows.ndim==2 and rows.shape[1]==10 and len(rows)>0 and (rows[:,2]==1).all()
    assert np.isfinite(rows).all() and (rows[:,7]>0).all() and (rows[:,4:6]>0).all()
    ix=category(rows[:,1])
    groups=[]
    for select in [ix>=0,ix==0,ix==1,ix==2]:
        sub=rows[select]
        h,d,l,g=sub[:,[4,5,7,8]].sum(0)
        assert len(sub) and min(h,d,l,g)>0
        groups.append([len(sub),float(g),float(h),float(l),float(d),float(g/h),float(l/d)])
    return groups


def fit(cards):
    chosen=[]
    edge=[]
    for fs in cards:
        for f in fs:
            if f.t<352:
                continue
            a=f.ranked()
            chosen.append(f.v[a])
            edge.append(f.past[a[f.k//2:],6])
    p=np.concatenate(edge)
    cuts=np.quantile(p,[.25,.50,.75])
    assert len(p)>3 and (np.diff(cuts)>0.).all() and cuts[0]>0.
    return dict(coeff=factors(np.concatenate(chosen)),bounds=cuts.tolist(),fringe=len(p))


def policies(features,timing,beta):
    """No realised durations, terminal flags or gradients are passed to the ranker."""
    assert features.shape==(len(timing),7) and beta.shape==(4,2)
    assert np.isfinite(beta).all() and (beta>0).all()
    raw=features[:,6]
    h=features[:,4]
    d=features[:,5]
    a,b=beta[0]
    x,y=beta[timing+1].T
    return np.array([raw,a*h-PRICE*b*d,x*h-PRICE*y*d])


def replay(frames,beta):
    assert tuple(f.t for f in frames)==TIME
    previous=np.full((6,4096),-1,dtype=np.int64)
    formal=[]
    marks=[]
    for f in frames:
        z=policies(f.past,f.age,beta)
        permitted=np.ones((6,f.size),dtype=bool)
        permitted[:3]=f.common
        prior=previous[:,f.lane]
        assert (prior<=f.origin).all()
        allowed=permitted&(prior!=f.origin[None,:])
        scores=np.where(allowed,np.vstack((z,z)),-np.inf)
        draw=np.argsort(-scores,axis=1,kind='stable')[:,:f.k]
        mask=np.zeros_like(allowed)
        np.put_along_axis(mask,draw,True,axis=1)
        mask&=scores>0.
        assert np.array_equal(mask[0],f.held) and np.array_equal(mask[3],f.held)
        assert (mask.sum(1)<=f.k).all() and not (mask&~allowed).any()
        previous[:,f.lane]=np.where(mask,f.origin,prior)
        if f.t>=352:
            formal.append(mask)
            marks.append(f)
    use=np.concatenate(formal,1)
    ids=np.concatenate([f.ids for f in marks])
    ages=np.concatenate([f.past[:,1] for f in marks])
    actual=np.concatenate([f.obs for f in marks])
    assert len(actual)==len(ids)==use.shape[1]
    assert len(np.unique(np.c_[ids,ages],axis=0))==len(ids)
    for test in use:
        assert len(np.unique(ids[test]))==test.sum()
    # Only here do realised labels meet the newly selected masks.
    return use,ids,ages,use.astype(np.float64)@actual


def movements(tape,i,j):
    chosen,ids,age,_=tape
    a,b=(np.flatnonzero(chosen[k]) for k in (i,j))
    match,x,y=np.intersect1d(ids[a],ids[b],assume_unique=True,return_indices=True)
    ax,by=a[x],b[y]
    result=[int((ax==by).sum()),int((age[ax]<age[by]).sum()),int((age[ax]>age[by]).sum()),
            len(a)-len(match),len(b)-len(match)]
    assert sum(result[:4])==len(a) and sum(result[:3])+result[-1]==len(b)
    return result


def calibration(mat,bounds,random=False):
    """Columns of mat: age, predicted saving and duration, measured saving and duration."""
    assert mat.ndim==2 and mat.shape[1]==5 and np.isfinite(mat).all()
    age,h,d,g,l=mat.T
    assert ((age>=8)&(age<=128)&(h>0)&(d>0)&(l>0)).all()
    z=h-PRICE*d
    if not random:
        assert (z>0).all()
    band=np.where(z<=0,0,1+np.searchsorted(bounds,z,side='right'))
    result=np.zeros((5,3,7))
    residual=g-h-PRICE*(l-d)
    np.add.at(result,(band,category(age)),np.column_stack((np.ones(len(z)),h,d,g,l,residual,residual**2)))
    assert result[:,:,0].sum()==len(h)
    return result
