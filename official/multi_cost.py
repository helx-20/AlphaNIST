"""Offline allocation. The same measured pair contributes once per proposed list."""
import numpy as np


def costs(values,expenses):
    """values is first-copy gain (or ratio), expenses is zero or the cost penalty."""
    assert values.ndim==expenses.ndim==1 and expenses.shape==values.shape
    assert np.isfinite(values).all() and np.isfinite(expenses).all()
    assert (values>=0).all() and (expenses>=0).all()
    return values[:,None]*np.array([1.,1./3.,1./6.])-expenses[:,None]


def assign(values,expenses,limit,cap=4):
    """Break ties by the old candidate order and then by copy number."""
    assert limit>=0 and cap in (2,3,4)
    mat=costs(values,expenses)[:,:cap-1]
    scores=mat.ravel()
    j=np.argsort(-scores,kind='stable')[:limit]
    j=j[scores[j]>0]
    hits=np.zeros_like(scores,dtype=bool)
    hits[j]=True
    hits=hits.reshape(mat.shape)
    assert (hits[:,1:]<=hits[:,:-1]).all()
    return hits.sum(1)


def evaluate(x,d,g):
    """x counts extra copies. Recorded paired g can be signed."""
    assert d.shape==x.shape==g.shape and np.all(d>=1)
    assert np.isfinite(d).all() and np.isfinite(g).all() and np.isin(x,np.arange(4)).all()
    return np.array([x@d,(2*x/(1.+x))@g])


def benefit(values,expenses,available,observed,d,g,limit=24):
    assert available.shape==values.shape and len(d)==len(observed)
    assert len(np.unique(available))==len(values) and len(np.unique(observed))==len(observed)
    a=assign(values,expenses,limit,2)
    b=assign(values,expenses,limit,4)
    assert ((a>0)|(b==0)).all() and b.sum()>=a.sum()
    ids=available[a>0]
    k=np.searchsorted(observed,ids)
    assert np.array_equal(observed[k],ids)
    m=costs(values,expenses)
    floor=m[a>0,0].min() if a.sum()==limit and limit else 0.
    count=np.bincount(b[a>0],minlength=4)
    assert count.sum()==len(ids) and count@np.arange(4)==b.sum()
    # A tied marginal can enter under the stable order, so keep it separate.
    above=(m[:,1:]>floor).sum(0)
    equal=((m[:,1:]==floor)&(m[:,1:]>0)).sum(0)
    assert count[2]+count[3]<=above[0]+equal[0] and count[3]<=above[1]+equal[1]
    amounts=np.r_[evaluate(a[a>0],d[k],g[k]),evaluate(b[a>0],d[k],g[k])]
    return np.r_[count,above,equal,int((b>=2).any()),int((b==3).any())],amounts,ids
