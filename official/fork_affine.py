"""Two affine score controls, fixed once prior to out-of-fold comparison."""
from hashlib import sha256
from pathlib import Path
import sys,json
import numpy as np
from control_stats import AXES,COUNT

SEED=7625431
REPS=10000
LIMIT=1.e-10
TESTS=('Q1-P1','Q1-B1','P1-B1','P0-B0','Q0-P0','Q1-P0','P1-P0','Q1-N0','interaction')
PRIMARY=TESTS[:2]


def matrices(x):
    """Each row is a sum of paired batches. Return C,C+D and M0,M1 by scale."""
    assert x.ndim==2 and x.shape[1]==COUNT and np.isfinite(x).all()
    n,m=x[:,0],x[:,7]
    assert (n>0).all() and (m>0).all()
    v=x[:,8:26].reshape(-1,2,3,3)/n[:,None,None,None]
    g=x[:,27:45].reshape(-1,2,3,3)/m[:,None,None,None]
    np.testing.assert_allclose(x[:,2:4]/n[:,None],v[:,:,0,0],rtol=1.e-10,atol=1.e-10)
    for z in (v,g):
        np.testing.assert_allclose(z,z.swapaxes(-1,-2),rtol=1.e-12,atol=1.e-12)
    c=x[:,1]/n
    d=x[:,26]/m
    assert (c>0.).all() and (d>=0.).all()
    return np.stack((c,c+d),1),np.stack((v,v-g),1)


def conditioning(block):
    assert block.shape==(3,3) and np.isfinite(block).all()
    h=block[1:,1:]
    a=h.diagonal()
    out=dict(diagonal=a.tolist(),ratio=None)
    if a.min()<=0.:
        return out
    d=np.sqrt(a)
    k=h/np.outer(d,d)
    eig=np.linalg.eigvalsh(k)
    out['ratio']=float(eig[0]/eig[-1])
    return out


def solve(block):
    q=conditioning(block)
    assert q['ratio'] is not None and q['ratio']>LIMIT
    h=block[1:,1:]
    d=np.sqrt(h.diagonal())
    u=block[1:,0]
    result=np.linalg.solve(h/np.outer(d,d),u/d)/d
    assert np.isfinite(result).all()
    np.testing.assert_allclose((h@result-u)/d,0.,atol=1.e-8*max(1.,np.linalg.norm(u/d)))
    return result


def audit(m,target,other):
    h=m[1:,1:]
    u=m[1:,0]
    r=u-h@other
    z=other-target
    a=np.r_[1.,-target]
    b=np.r_[1.,-other]
    diff=b@m@b-a@m@a
    d=np.sqrt(h.diagonal())
    residual=(r/d)@np.linalg.solve(h/np.outer(d,d),r/d)
    penalty=z@h@z
    tol=2.e-9*max(abs(m[0,0]),abs(penalty),1.e-14)
    np.testing.assert_allclose([diff,residual],[penalty,penalty],atol=tol,rtol=1.e-8)
    assert penalty>=-tol
    return dict(substitution=float(diff),residual=float(residual),distance=float(penalty))


def fit(x):
    assert x.shape==(96,COUNT)
    c,m=matrices(x.sum(0,keepdims=True))
    v,h=m[0,:,0]
    status=[conditioning(z) for z in (v,h)]
    answer=dict(diagnostics=status,prices=c[0].tolist(),raw=[v.tolist(),h.tolist()],limit=LIMIT,
                inputs=sha256(np.ascontiguousarray(x,dtype='<f8').tobytes()).hexdigest(),coef=None)
    if any(d['ratio'] is None or d['ratio']<=LIMIT for d in status):
        return answer
    p,q=map(solve,(v,h))
    coef={'P':p.tolist(),'Q':q.tolist(),'N':[0.,0.],'B':[0.,1.]}
    answer.update(coef=coef,proof={'plain':audit(v,p,q),'fork':audit(h,q,p)})
    return answer


def values(x,coef):
    c,m=matrices(x)
    j={}
    assert set(coef)==set('PQNB') and coef['B']==[0.,1.] and coef['N']==[0.,0.]
    for name,b in coef.items():
        a=np.r_[1.,-np.asarray(b)]
        for i in (0,1):
            v=np.einsum('i,nsij,j->ns',a,m[:,i],a)*c[:,i,None]
            assert np.isfinite(v).all() and (v>0.).all()
            j[name+str(i)]=v
    out=[]
    for label in TESTS[:-1]:
        left,right=label.split('-')
        out.append((j[left]-j[right])/j['N0'])
    out.append(out[0]-out[4])
    np.testing.assert_allclose(out[0],out[1]-out[2],rtol=0.,atol=1.e-12)
    np.testing.assert_allclose(out[5],out[0]+out[6],rtol=0.,atol=1.e-12)
    np.testing.assert_allclose(out[-1],(j['Q1']-j['Q0']-j['P1']+j['P0'])/j['N0'],atol=1.e-12)
    return np.stack(out,axis=1),j


def evaluate(x,coef):
    assert x.shape==(96,COUNT)
    rng=np.random.default_rng(SEED)
    r=rng.multinomial(96,np.full(96,1/96.),size=REPS)
    actual,j=values(x.sum(0,keepdims=True),coef)
    theta=actual[0]
    y=values(r@x,coef)[0]
    assert y.shape==(REPS,len(TESTS),2) and np.isfinite(y).all()
    se=y.std(0,ddof=1)
    active=se>1.e-14
    crit=None
    if active.any():
        crit=float(np.quantile(np.abs((y[:,active]-theta[active])/se[active]).max(1),.95))
    results={}
    tests={}
    for i,k in enumerate(TESTS):
        results[k]={}
        for l,axis in enumerate(AXES):
            v,s=map(float,(theta[i,l],se[i,l]))
            h=crit*s if active[i,l] else None
            results[k][axis]=dict(value=v,se=s,joint=[v-h,v+h] if h is not None else None)
        a,b=[results[k][axis]['joint'] for axis in AXES]
        tests[k]=a is not None and b is not None and a[1]<0. and b[0]<=0.
    return dict(defined=int(active.sum()),critical=crit,values=results,checks=tests,
                passed=all(tests[k] for k in PRIMARY),family=theta.size,draws=REPS,seed=SEED,
                costs={k:v[0].tolist() for k,v in j.items()})


def analyze(x):
    x=np.asarray(x,dtype=np.float64)
    assert x.shape==(192,COUNT)
    f=fit(x[:96])
    scores=None if f['coef'] is None else evaluate(x[96:],f['coef'])
    return dict(fit=f,scores=scores)


def run(folder):
    from control_note import validate
    _,_,full,pins=validate(folder)
    y=full['held']
    assert full['records'][192]['index']==25196 and full['records'][384]['index']==25292
    x=np.asarray(y['measure'],dtype=float)
    assert full['records'][-1]['index']==25387
    report=analyze(x)
    return dict(sources=pins,fit_batches=[25196,25291],test_batches=[25292,25387],
                counts=[[int(k) for k in a.sum(0)[[0,7]]] for a in np.split(x,2)],**report)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=1))
