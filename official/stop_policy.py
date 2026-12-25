"""Causal stopping policy. Its only update after the fork is a count of live branches."""
import numpy as np
from refit_head import PRICE

EDGES=(1,2,3)
FULL=3    # zero-based choice after all three decisions
REG=.01


def features(weight,age,offset,gain,length):
    assert weight.shape==age.shape==offset.shape==gain.shape==length.shape and weight.ndim==1
    assert (weight>0).all() and (gain>0).all() and (length>=1.).all()
    assert (age>=8).all() and (age<=128).all() and np.isin(offset,[8,16,24,32]).all()
    merit=np.maximum(0.,gain-PRICE*length)
    x=np.column_stack((np.log(weight),np.log(gain),np.log(length),np.log1p(merit),age,offset))
    assert np.isfinite(x).all()
    return x


def basis(x,model):
    assert x.ndim==2 and x.shape[1]==6
    m=np.asarray(model['mean'])
    sd=np.asarray(model['sd'])
    z=np.divide(x-m,sd,out=np.zeros_like(x,dtype=float),where=sd>0).clip(-5.,5.)
    a,b=np.triu_indices(6)
    return np.column_stack((np.ones(len(x)),z,z[:,a]*z[:,b]))


def ridge(x,y):
    n=len(x)
    assert y.shape==(n,) and np.isfinite(y).all()
    if n<64:
        return dict(n=n)
    sd=x.std(0)
    sd[np.ptp(x,axis=0)==0.]=0.
    obj=dict(n=n,mean=x.mean(0).tolist(),sd=sd.tolist())
    z=basis(x,obj)
    mat=z.T@z/n
    mat[1:,1:]+=REG*np.eye(z.shape[1]-1)
    beta=np.linalg.solve(mat,z.T@y/n)
    assert np.isfinite(beta).all()
    obj.update(beta=beta.tolist())
    return obj


def release(model,x,alive):
    """The caller supplies only counts at this edge, never a retained-side flag."""
    assert alive.shape==(len(x),) and np.isin(alive,[0,1,2]).all()
    result=np.zeros(len(x),bool)
    for n in (1,2):
        m=model[str(n)]
        ids=alive==n
        if m['n']>=64:
            result[ids]=basis(x[ids],m)@np.array(m['beta'])>0.
    return result


def fit(x,alive,s,r,price):
    assert x.shape==(len(s),6) and alive.shape==s.shape==r.shape==(len(x),3)
    assert np.isfinite(price) and price>0.
    cash=price*s-r
    assert np.isfinite(cash).all()
    continuation=np.zeros(len(x))
    rules={}
    for k in (2,1,0):
        y=cash[:,k]-continuation
        a=alive[:,k]
        rules[str(k+1)]=node={str(h):ridge(x[a==h],y[a==h]) for h in (1,2)}
        take=release(node,x,a)
        assert not take[a==0].any()
        assert not cash[a==0,k:].any()
        continuation[take]=cash[take,k]
    return dict(price=price,rules=rules)


def execute(model,x,alive):
    assert alive.shape==(len(x),3) and (alive[:,1:]<=alive[:,:-1]).all()
    pending=np.ones(len(x),bool)
    outcome=np.full(len(x),FULL,int)
    history=[]
    for k in range(3):
        ids=np.flatnonzero(pending)
        a=alive[ids,k]
        stop=release(model['rules'][str(k+1)],x[ids],a)
        done=a==0
        assert not (done&stop).any()
        outcome[ids[stop]]=k
        pending[ids[stop|done]]=False
        history.append([len(ids),done.sum(),stop.sum(),pending.sum(),
                        (stop&(a==1)).sum(),(stop&(a==2)).sum()])
    return outcome,np.array(history,dtype=int)
