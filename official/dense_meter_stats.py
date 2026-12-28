"""Paired whole-batch uncertainty. No episode or minibatch is independently resampled."""
import json,sys
from pathlib import Path
import numpy as np

ARMS=('P','M','D')
SEED=97841
B=10_000


def summarize(d,o):
    """Return variance, cross-batch mean products and every delete-one estimate."""
    d=np.asarray(d,dtype=float)
    o=np.asarray(o,dtype=float)
    n=len(d)
    assert n>=4 and d.shape==o.shape==(n,2,3,3)
    assert np.isfinite(d).all() and np.isfinite(o).all()
    np.testing.assert_allclose(d,d.swapaxes(-1,-2),rtol=2.e-12,atol=1.e-13)
    total=o.sum(axis=0)
    np.testing.assert_allclose(total,total.swapaxes(-1,-2),rtol=2.e-10,atol=1.e-12)
    trace=d.sum(axis=0)
    keep=np.r_[n,np.full(n,n-1)].reshape(-1,1,1,1)
    within=np.concatenate((trace[None],trace-d))/keep
    cross=np.concatenate((total[None],total-o-o.swapaxes(-1,-2)))/(keep*(keep-1))
    var=np.diagonal(within-cross,axis1=-2,axis2=-1)
    assert np.isfinite(var).all() and (var>0).all()
    return var,cross


def measures(var,cross):
    out={}
    missing=[]
    for j,prefix in enumerate(('sweep','mini')):
        k=prefix+'_'
        v=var[:,j]
        c=cross[:,j]
        for a,b in ((1,0),(2,0),(2,1)):
            out[k+'delta_'+ARMS[a]+ARMS[b]]=100*(v[:,a]/v[:,b]-1.)
        p=out[k+'signal_P']=c[:,0,0]
        for i,m in enumerate(ARMS[1:],1):
            s=out[k+'cross_'+m]=c[:,i,0]
            out[k+'shift2_'+m]=c[:,i,i]-2*s+p
            if p.min()>0 and s.min()>0:
                a=out[k+'project_'+m]=s/p
                out[k+'matched_'+m]=100*(v[:,i]/(a*a*v[:,0])-1)
            else:
                missing.extend([k+'project_'+m,k+'matched_'+m])
    assert len(out)+len(missing)==24
    return out,missing


def simultaneous(estimates,seed=SEED,boots=B):
    names=list(estimates)
    full,*rest=np.stack([estimates[k] for k in names],axis=1)
    n=len(rest)
    leave=np.stack(rest)
    psi=-(n-1)*(leave-leave.mean(0))
    se=np.linalg.norm(psi,axis=0)/np.sqrt(n*(n-1))
    assert np.isfinite(psi).all() and (se>0).all()
    mult=np.random.default_rng(seed).standard_normal((boots,n))
    z=mult@(psi/np.linalg.norm(psi,axis=0))
    critical=float(np.quantile(abs(z).max(axis=1),.95))
    rows={}
    for k,x,r in zip(names,full,se,strict=True):
        rows[k]=dict(point=float(x),se=float(r),lo=float(x-critical*r),hi=float(x+critical*r))
    for j in ('sweep_','mini_'):
        for m in ('M','D'):
            reliable=rows[j+'signal_P']['lo']>0 and rows[j+'cross_'+m]['lo']>0
            for a in ('project_','matched_'):
                if j+a+m in rows:
                    rows[j+a+m]['identified']=bool(reliable)
    return dict(seed=seed,draws=boots,n=n,critical=critical,estimates=rows)


def panel(rows,segment,scale):
    arr=lambda field:np.asarray([r['summary'][scale][field][segment] for r in rows])
    var,cross=summarize(arr('self'),arr('other'))
    m,absent=measures(var,cross)
    return dict(**simultaneous(m),variance=var[0].tolist(),signals=cross[0].tolist(),omitted=absent)


def analysis(path):
    from hashlib import sha256
    b=path.read_bytes()
    data=json.loads(b)
    r=data['rows']
    assert len(r)==96 and data['segments']==[0,352] and data['columns']==['sweep','mini']
    assert data['run']=='formal' and data['arms']==['plain','mildbag','deepbag']
    assert [v['cards'][0]['plain']['index'] for v in r]==list(range(972000,972096))
    facts={}
    for arm in data['arms']:
        z=[a[arm] for row in r for a in row['cards']]
        counts=np.sum([a['count'] for a in z],axis=0)
        assert counts[0]==0 and counts[1]==sum(counts[2:])
        facts[arm]=dict(count=counts.tolist(),starts=sum(a['starts'] for a in z),
                        gaps=max(b['gap'] for a in z for b in a['gradients']),
                        std=[float(np.mean([a['gradients'][j]['std'] for a in z])) for j in [0,1]])
    return dict(source=sha256(b).hexdigest(),actor=data['actor'],tables=data['tables'],details=facts,
                groups={name:{scale:panel(r,j,scale) for scale in ('full','mean_only')}
                        for j,name in enumerate(('first','settled'))})


if __name__=='__main__':
    result=analysis(Path(sys.argv[1]))
    with Path(sys.argv[2]).open('x') as f:
        json.dump(result,f,sort_keys=True,indent=2,allow_nan=False)
        f.write('\n')
    for k,rate in result['groups'].items():
        for scale,raw in rate.items():
            print(k,scale,raw['critical'],len(raw['estimates']),raw['omitted'])
            for name,r in raw['estimates'].items():
                if 'delta_' in name or 'matched_' in name or 'project_' in name:
                    print(name,*[round(r[key],5) for key in ('point','lo','hi')],r.get('identified',''))
