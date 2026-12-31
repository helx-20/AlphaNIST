"""One frozen-history prediction per start. Use paired visits, including normalizer variation."""
import numpy as np
from scipy.special import expit

PAIRS=('HP','EH','DE','DH','DP')
LABELS=('draw','per_step','variance','nll')
SEED=1057310


def summarize_force(x,n):
    assert x.ndim==1 and np.isfinite(x).all() and x.min()>=0
    assert n.ndim==1 and n.dtype.kind in 'iu' and n.min()>=1 and len(x)==n.sum()
    start=np.cumsum(n)-n
    age=np.arange(len(x))-np.repeat(start,n)
    cols=[np.maximum.reduceat(v,start) for v in (x,np.where(age<8,x,0))]
    cols.extend(np.add.reduceat((x>u).astype(np.int64),start) for u in (5,20))
    return np.log1p(np.column_stack(cols).astype(np.float64))


def fraction(p):
    assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
    return np.clip(p,1.e-12,1.-1.e-12)


def features(risk,code,n,end,dense):
    assert risk.shape==code.shape==n.shape and end.shape==(len(n),4) and dense.shape==(len(n),6)
    r=fraction(risk)
    x=np.column_stack((np.log(r/(1-r)),np.log(n.astype(np.float64)),code==1,code==2))
    ok=(code==0)[:,None]
    v=np.column_stack((x,end*ok))
    w=np.column_stack((v,dense*ok))
    assert np.isfinite(w).all() and np.isin(code,[0,1,2]).all() and n.min()>0
    assert np.all(w[code!=0,4:]==0)
    return dict(H=x,E=v,D=w)


def fit(x,f,c=None):
    # Deterministic damped Newton. Penalty 5||b||², intercept is not penalized.
    avg=x.mean(0)
    std=x.std(0)
    std[std<1.e-10]=1.
    z=np.column_stack((np.ones(len(x)),(x-avg)/std))
    reg=np.diag(np.r_[0.,np.full(x.shape[1],10.)])
    assert np.all((f>=0)&(f<=1)) and 0<f.mean()<1
    b=np.r_[np.log(f.mean()/(1.-f.mean())),np.zeros(x.shape[1])]
    def value(b):
        h=z@b
        return np.logaddexp(0.,h).sum()-h@f+.5*(b@reg@b)
    for j in range(60):
        p=expit(z@b)
        grad=z.T@(p-f)+reg@b
        h=z.T@(z*(p*(1-p))[:,None])+reg
        d=np.linalg.solve(h,grad)
        if float(grad@d)<1.e-14:
            break
        eta=1.
        v=value(b)
        while value(b-eta*d)>v-1.e-4*eta*(grad@d)+1.e-10:
            eta*=.5
            assert eta>1.e-9
        b-=eta*d
    assert np.linalg.norm(grad,ord=np.inf)<1.e-4 and j<59
    out=dict(center=avg,scale=std,beta=b,gradient=np.max(np.abs(grad)),iters=j+1,n=len(f))
    if c is not None:
        out['cost']=np.linalg.solve(z.T@z+reg,z.T@c)
    return out


def forecast(x,a):
    z=np.column_stack((np.ones(len(x)),(x-a['center'])/a['scale']))
    cost=np.clip(z@a['cost'],1.,350.) if 'cost' in a else None
    return fraction(expit(z@a['beta'])),cost


def predict_all(x,task,base,training,code,length):
    assert code.shape==length.shape==(2,len(task)) and training.dtype==bool
    assert np.all(code[:,training]>=0) and np.all(length[:,training]>0)
    pred={'P':fraction(base)}
    cost=np.zeros(len(task))
    models={}
    for k,a in x.items():
        pred[k]=np.zeros(len(task))
        models[k]=[]
        for t in range(5):
            u=(task==t)&training
            f=(code[:,u]>0).mean(0)
            m=fit(a[u],f,length[:,u].mean(0) if k=='H' else None)
            models[k].append(m)
            v=task==t
            pred[k][v],time=forecast(a[v],m)
            if time is not None:
                cost[v]=time
        assert (pred[k]>0).all() and (pred[k]<1).all()
    assert cost.min()>=1 and cost.max()<=350
    scores={'U':np.ones(len(task)), 'P':base}
    scores.update({k:np.sqrt(pred[k]/cost) for k in x})
    return models,pred,scores


def measure(task,score,forecast,code,length,w=None):
    assert code.shape==length.shape==(2,len(task))
    assert np.array_equal(np.unique(task),np.arange(5)) and np.all(score>0) and np.isfinite(score).all()
    assert np.isin(code,[0,1,2]).all() and length.min()>=1 and length.max()<=350
    f=(code>0).mean(0)
    c=length.mean(0)
    if w is None:
        w=np.ones(len(task))
    assert (w>0).all()
    size=np.bincount(task,w)[task]
    p=.2*w/size
    def avg(x):
        return np.bincount(task,w*x)[task]/size
    z=score/avg(score)
    a=.5+.5*z
    q=p*a
    assert np.allclose(np.bincount(task,q),.2) and a.min()>=.5
    def slope(y,dy=0.):
        u=p*(y-avg(y)-(z-1)*avg((a-.5)*dy))
        assert np.max(np.abs(np.bincount(task,u)))<1.e-10
        return u
    # Per-visit F² = F. Squaring a two-visit mean would erase variation within a start.
    mu=p@f
    draw=q@f
    time=q@c
    second=p@(f/a)
    assert np.isclose(mu,q@(f/a)) and np.isclose(second,q@(f/(a*a)))
    v=second-mu**2
    assert v>0 and 0<mu<1
    dd=slope(a*f,f)
    dt=slope(a*c,c)
    dv=slope(f/a,-f/(a*a))-2*mu*slope(f)
    loss=0.*f if forecast is None else -f*np.log(forecast)-(1.-f)*np.log1p(-forecast)
    stats=np.array([1.e4*draw,1.e6*draw/time,time*v,p@loss])
    influence=np.column_stack((1.e4*dd,1.e6*(dd-dt*draw/time)/time,time*dv+v*dt,slope(loss)))
    row=dict(cost=time,mean=mu,maximum_weight=1/a.min(),second=second,
             ratio=time*v/((p@c)*mu*(1.-mu)),**dict(zip(LABELS,stats,strict=True)))
    if forecast is None:
        row['nll']=None
    return stats,influence,row


def panel(task,pred,scores,code,length):
    take=(code>=0).all(0)
    assert take.any()
    t=task[take]
    d={k:measure(t,v[take],pred[k][take] if k in pred else None,code[:,take],length[:,take])
       for k,v in scores.items()}
    assert np.isclose(d['U'][2]['ratio'],1)
    vals=[]
    mat=[]
    for a,b in PAIRS:
        x,u,_=d[a]
        y,v,_=d[b]
        h=x-y
        g=u-v
        h[2]=100.*(x[2]/y[2]-1.)
        g[:,2]=100./y[2]*(u[:,2]-v[:,2]*x[2]/y[2])
        vals.extend(h)
        mat.append(g)
    rows=np.zeros((len(task),len(vals)))
    rows[take]=np.column_stack(mat)
    result=dict(n=len(t),tasks=np.bincount(t),fail=(code[:,take]>0).sum(1),
                safety=(code[:,take]==1).sum(1),methods={k:v[2] for k,v in d.items()})
    return np.array(vals),rows,result


def simultaneous(records,reps=10000):
    assert len(records)==3 and all(len(d[0])==20 for d in records)
    keys=[str(v)+'_'+p+'_'+m for v in [108,112,116,'mean'] for p in PAIRS for m in LABELS]
    val=np.stack([v[0] for v in records])
    stat=np.r_[val.ravel(),val.mean(0)]
    data=[v[1] for v in records]
    mat=np.column_stack(data+[np.mean(data,axis=0)])
    assert mat.shape[1]==len(keys)==80 and np.isfinite(mat).all()
    se=np.linalg.norm(mat,axis=0)
    assert np.all(se>1.e-14)
    mat/=se
    rng=np.random.default_rng(SEED)
    maxes=[]
    for start in range(0,reps,80):
        signs=2*rng.integers(2,size=(min(reps-start,80),len(mat)),dtype=np.int8)-1
        maxes.extend(np.max(np.abs(signs@mat),axis=1))
    q=float(np.quantile(maxes,.95,method='higher'))
    tests={k:dict(value=v,se=s,joint=[v-q*s,v+q*s])
           for k,v,s in zip(keys,stat,se,strict=True)}
    return dict(seed=SEED,count=reps,critical=q,tests=tests)
