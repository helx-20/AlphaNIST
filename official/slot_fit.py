"""Estimate an allocation from first-frame data. No evaluation-bank rows are read."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from moment_law import propose,solve
from slot_data import stamp

RANDOM_STATE=8025122
MIX=(0.,.25,.5,.75,1.)


def predict(x,i,y):
    assert len(y)==len(i) and (y>=0).all() and np.isfinite(y).all()
    m=float(y.mean())
    if m==0.:
        return np.zeros(len(x)),dict(mean=m,iterations=0)
    reg=HistGradientBoostingRegressor(loss='poisson',learning_rate=.07,max_iter=100,
         max_leaf_nodes=15,min_samples_leaf=256,early_stopping=False,random_state=RANDOM_STATE)
    reg.fit(x[i],y/m)
    assert reg.n_iter_==100 and not reg.do_early_stopping_
    # The result is retained only as an allocation in the original slot order.
    z=np.concatenate([reg.predict(u) for u in np.array_split(x,8)])*m
    assert np.isfinite(z).all() and (z>=0).all()
    return z,dict(mean=m,iterations=int(reg.n_iter_))


def moments(q,z):
    i=z['slot']
    assert i.ndim==1 and len(i)>0 and 0<=i.min()<=i.max()<len(q)
    t=z['steps'].astype(float)
    b=z['values'][:,0]*(len(q)*q[i])**2
    assert np.isfinite(b).all() and np.all((t>=1)&(t<=350)) and b.mean()>0.
    return i,t,b


def tree(x,q,z):
    n=len(q)
    assert x.ndim==2 and x.shape[0]==n and np.isfinite(x).all()
    i,t,b=moments(q,z)
    cost,info=predict(x,i,t)
    pos,hi=predict(x,i,np.maximum(b,0.))
    neg,lo=predict(x,i,np.maximum(-b,0.))
    floor=.001*b.mean()
    v=pos-neg
    a=np.clip(cost,1.,350.)
    w=np.maximum(v,floor)
    prob,cert=solve(a,w/(n*n),np.full(n,.5/n))
    assert abs(prob.sum()-1.)<1.e-11 and np.min(prob)>=.5/n
    bound=len(cert.pop('active'))
    assert bound==np.count_nonzero(prob==.5/n)
    fields=dict(length=info,positive=hi,negative=lo,observation=int((b<0.).sum()),
                floor=float(floor),limited=int((v<floor).sum()),clamped=int((a!=cost).sum()),
                bound=bound,optimizer=cert,moment=stamp(w),cost=stamp(a),probability=stamp(prob))
    return prob,fields


def samples(z,mask):
    return {k:v[mask] for k,v in z.items()}


def ten(q,z):
    return propose(q,z['slot'],z['steps'],z['values'][:,0])[1][:,3]


def blend(a,b,mix):
    assert mix in MIX and a.shape==b.shape and min(a.min(),b.min())>=.5/len(a)
    t=(1.-mix)*a+mix*b
    assert np.isfinite(t).all() and t.min()>=.5/len(t) and abs(t.sum()-1.)<1.e-11
    return t


def evaluate(z,q,a,b):
    i=z['slot']
    out=[]
    for c in MIX:
        r=blend(a,b,c)[i]/q[i]
        out.append([len(i),float(r@z['steps']),float(np.sum(z['values'][:,0]/r))])
    return np.array(out)


def choose(x):
    assert x.shape==(3,len(MIX),3) and np.isfinite(x).all()
    assert np.all(x[:,:,0]>0.) and np.all(x[:,:,0]==x[:,:1,0])
    n,t,v=x.sum(0).T
    assert (t>0.).all() and (v>0.).all()
    cost=(t/n)*(v/n)
    return MIX[cost.argmin()],cost.tolist()


def fit(x,q,z,reference=None,verbose=False):
    assert np.array_equal(np.unique(z['block']),np.arange(288))
    groups=z['block']//96
    rows=[]
    certificates=[]
    for j in range(3):
        train=samples(z,groups!=j)
        valid=samples(z,groups==j)
        a=ten(q,train)
        b,info=tree(x,q,train)
        rows.append(evaluate(valid,q,a,b))
        shared=int(np.isin(valid['slot'],np.unique(train['slot'])).sum())
        certificates.append(dict(info,train=len(train['slot']),valid=len(valid['slot']),
                                 shared=shared,ten=stamp(a)))
        if verbose:
            import sys
            print('fold',j,shared,len(valid['slot']),info['bound'],file=sys.stderr,flush=True)
    rows=np.stack(rows)
    amount,cost=choose(rows)
    a=ten(q,z)
    if reference is not None:
        np.testing.assert_array_equal(a,reference)
    b,info=tree(x,q,z)
    out=blend(a,b,amount)
    return out,dict(combination=amount,cost=cost,grid=list(MIX),source=stamp(q),deciles=stamp(a),
                    folds=certificates,sums=rows.tolist(),full=info,sha=stamp(out),
                    variation=float(abs(out-a).sum()/2.),current=float(abs(out-q).sum()/2.),
                    smallest=float(out.min()*len(q)),largest=float(out.max()*len(q)))
