"""Paired total covariance over complete data pools, not nominal subgroups."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

from dense_meter_stats import summarize

CODES='CRB'
SEED=97849
DRAW=10000


def split(d,o,w):
    between,prod=summarize(d,o)
    w=np.asarray(w,np.float64)
    n=len(w)
    assert w.shape==(len(d),2,3)
    assert np.isfinite(w).all() and (w>0).all()
    within=np.concatenate((w.mean(0,keepdims=True),(w.sum(0)-w)/(n-1)),axis=0)
    return between,within,prod


def metrics(t,w,means):
    rows={}
    for h,label in enumerate(('sweep','mini')):
        v=t[:,h]+w[:,h]
        m=means[:,h]
        for a,b in ((2,0),(2,1),(1,0)):
            x=label+'_'+CODES[a]+CODES[b]
            rows[x+'_variance']=100*(v[:,a]/v[:,b]-1)
            if a==2:
                bias=m[:,a,a]+m[:,b,b]-m[:,a,b]-m[:,b,a]
                rows[x+'_bias2']=100*bias/v[:,b]
                rows[x+'_mse']=100*((v[:,a]+bias)/v[:,b]-1)
            if (a,b)==(2,1):
                for key,z in (('within',w),('between',t)):
                    rows[x+'_'+key]=100*(z[:,h,a]-z[:,h,b])/v[:,b]
                np.testing.assert_allclose(rows[x+'_within']+rows[x+'_between'],rows[x+'_variance'],
                                           rtol=1e-11,atol=1e-10)
    assert len(rows)==18
    return rows


def simultaneous(values,draws=DRAW):
    full,*deleted=np.stack(list(values.values()),axis=1)
    leave=np.asarray(deleted)
    n=len(leave)
    assert n>=4 and np.isfinite(full).all() and np.isfinite(leave).all()
    z=-(n-1)*(leave-leave.mean(0))
    norm=np.linalg.norm(z,axis=0)
    assert np.all(norm>0)
    se=norm/np.sqrt(n*(n-1))
    g=np.random.default_rng(SEED).standard_normal((draws,n))
    c=float(np.quantile(np.max(np.abs(g@(z/norm)),axis=1),.95))
    table={k:dict(point=float(x),se=float(s),lo=float(x-c*s),hi=float(x+c*s))
           for k,x,s in zip(values,full,se,strict=True)}
    gate={key:all(table[f'{key}_B{m}_{f}']['hi']< -50 for m in 'CR' for f in ['variance','mse'])
          for key in ('sweep','mini')}
    return dict(critical=c,seed=SEED,draws=draws,n=n,rows=table,passed=gate)


def summary(d,o,w):
    t,b,means=split(d,o,w)
    stats=simultaneous(metrics(t,b,means))
    pieces={}
    for j,k in enumerate(('sweep','mini')):
        v=t[0,j]+b[0,j]
        r=stats['rows'][k+'_BR_bias2']['point']
        pieces[k]=dict(between=t[0,j].tolist(),within=b[0,j].tolist(),total=v.tolist(),
                       bias2_B_R=r*v[1]/100,
                       required_within_cut_pct=float((.5*v[1]+t[0,j,2]-t[0,j,1]+r*v[1]/100)/b[0,j,1]*100),
                       observed_within_cut_pct=float((b[0,j,1]-b[0,j,2])/b[0,j,1]*100))
    return dict(**stats,pieces=pieces)


def run(path):
    raw=path.read_bytes()
    data=json.loads(raw)
    assert data['part']=='formal' and data['methods']==['time','shuffle','balance']
    rows=data['rows']
    assert len(rows)==96
    assert [v['index'] for v in rows]==list(range(974000,974096))
    args=[np.stack([v[k] for v in rows]) for k in ('self','other','within')]
    return dict(source=sha256(raw).hexdigest(),actor=data['actor'],codes=CODES,**summary(*args))


if __name__=='__main__':
    result=run(Path(sys.argv[1]))
    with open(sys.argv[2],'x') as f:
        json.dump(result,f,allow_nan=False,sort_keys=True,indent=2)
        f.write('\n')
    print(result['critical'],result['passed'])
    for k,x in result['rows'].items():
        print(k,*(round(x[h],4) for h in ('point','lo','hi')))
