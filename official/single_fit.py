"""Predict linear first-action effects from original rollouts only. No outcomes in the input."""
import numpy as np
from single_data import merge

RIDGE=(.003,.03,.3,3.,30.)


def state(x,rich):
    p=x['prob'][:,None]
    spread=p*(1.-p)
    t=np.eye(5)[x['task'].astype(int)]
    a=x['age'][:,None]/128.
    z=[t,p,spread,a,a*a,x['value'][:,None],x['mu'],t*p,t*spread,t*a]
    if rich:
        z.extend([x['policy'],x['policy']*spread])
    return np.concatenate(z,axis=1).astype(float)


def features(x,avg,std):
    v=np.clip((x-avg)/std,-5.,5.)
    assert np.isfinite(v).all()
    return np.column_stack((np.ones(len(x)),v))


def fit(data,rich,ridge):
    s=state(data,rich)
    n=len(s)
    avg=s.mean(0)
    std=s.std(0)
    std[std<1.e-7]=1.
    x=features(s,avg,std)
    # Select original channel before reading any outcome or innovation for fitting.
    y=(data['success'][:,0]-(1.-data['prob']))[:,None]*data['eps'][:,0]
    lhs=x.T@x/n
    rhs=x.T@y/n
    eye=np.eye(len(rhs))
    eye[0,0]=0.
    return [dict(average=avg,sd=std,rich=rich,ridge=h,coef=np.linalg.solve(lhs+h*eye,rhs))
            for h in ridge]


def beta(x,model):
    return features(state(x,model['rich']),model['average'],model['sd'])@model['coef']


def gain(x,model):
    pred=(beta(x,model)*x['eps'][:,0]).sum(1)
    target=x['success'][:,0]-(1.-x['prob'])
    return float(np.mean(2.*target*pred-pred**2))


def choose(first,second):
    rows=[]
    for rich in (False,True):
        for model in fit(first,rich,RIDGE):
            rows.append(dict(rich=rich,ridge=model['ridge'],validation=gain(second,model)))
    i=max(range(len(rows)),key=lambda j:rows[j]['validation'])
    best=rows[i]
    model,=fit(merge([first,second]),best['rich'],[best['ridge']])
    return model,dict(all=rows,selected=i,fit=[len(first['age']),len(second['age'])])


def scores(x,model):
    w=beta(x,model)
    p=x['prob']
    risk=p*(1.-p)
    learned=(w*w).sum(1)
    return np.column_stack([risk,learned])


def projected(x,model):
    y=x['success'][:,0]-x['success'][:,1]
    d=(beta(x,model)*(x['eps'][:,0]-x['eps'][:,1])).sum(1)
    ok=x['width']!=0
    assert (d[~ok]==0).all()
    return np.array([ok.sum(),(d*y).sum(),(d*d).sum()/2.,np.abs(y[ok]).sum()])


def grouping(x,high):
    a,b,c=x['success'].T
    assert len(high)==len(a) and high.dtype==np.bool_
    vals=np.stack([np.ones(len(a)),(a-b)**2,(a-c)**2,(b-c)**2],1)
    return np.array([[vals[(x['width']==d)&(high==q)].sum(0) for d in (0,1,8)]
                     for q in (False,True)])


def difference(b):
    # ..., low/high, width (0,1,8), columns (n,ab,ac,bc).
    n,ab,ac,bc=np.moveaxis(b,-1,0)
    amounts=np.stack([ab,(ac-bc)*.5],axis=-1)
    y=np.divide(amounts,n[...,None],out=np.full_like(amounts,np.nan),where=n[...,None]>0)
    z=y[...,1:,:]-y[...,:1,:]
    return z[...,1,:,:]-z[...,0,:,:]


def rates(b):
    n,prod,var,_=np.moveaxis(b,-1,0)
    assert np.all(n>0)
    return (prod-var)/n


def comparisons(names,observed,draw):
    from action_stats import interval
    obs=observed.reshape(-1)
    samples=draw.reshape(10000,-1)
    assert len(names)==len(obs)==samples.shape[1]
    assert len(names)==len(set(names))
    ok=(np.isfinite(obs)&np.isfinite(samples).all(0))
    use=[n for n,b in zip(names,ok,strict=True) if b]
    ans=interval(use,obs[ok],samples[:,ok])
    for name,b in zip(names,ok,strict=True):
        if not b: ans['comparisons'][name]=None
    ans['requested']=len(names)
    return ans


def weights(rng,n=48):
    return rng.multinomial(n,np.ones(n)/n,size=10000)


def block_sample(freq,x):
    assert len(x)==freq.shape[1]
    return (freq@x.reshape(len(x),-1)).reshape(len(freq),*x.shape[1:])
