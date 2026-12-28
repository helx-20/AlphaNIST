"""Nested variance and bias estimates for actual actor parameter increments."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np

SEED=976096
DRAW=10000


def allmeans(z):
    z=np.asarray(z,dtype=np.float64)
    s=z.sum(0)
    n=len(z)
    assert n>=4 and np.isfinite(z).all()
    return np.concatenate(((s/n)[None],(s-z)/(n-1)))


def measures(d,o,order,dispersion,second):
    d,o=np.asarray(d,dtype=float),np.asarray(o,dtype=float)
    n=len(d)
    assert n>=4 and d.shape==o.shape==(n,3,3) and np.isfinite(o).all()
    np.testing.assert_allclose(d,d.transpose(0,2,1),rtol=1e-11,atol=1e-14)
    sums=o.sum(0)
    np.testing.assert_allclose(sums,sums.T,rtol=1e-11,atol=1e-14)
    keep=np.r_[n,np.full(n,n-1)].reshape(-1,1,1)
    cross=np.concatenate((sums[None],sums-o-o.transpose(0,2,1)))/(keep*(keep-1))
    diag=lambda x:np.diagonal(x,axis1=-2,axis2=-1)
    assert np.shape(order)==np.shape(dispersion)==np.shape(second)==(n,3)
    assert np.min(order)>0 and np.min(dispersion)>=0
    np.testing.assert_allclose(diag(d)+np.asarray(dispersion)+np.asarray(order)/2,
                               second,rtol=1e-10,atol=1e-17)
    w=allmeans(order)
    g=allmeans(dispersion)-3*w/8
    t=diag(allmeans(d)-cross)-w/8
    v=w+g+t
    np.testing.assert_allclose(v,allmeans(second)-diag(cross),rtol=1e-10,atol=1e-17)
    assert (v>0).all() and np.isfinite(v).all()
    rows={}
    pieces=dict(pool=t,group=g,permutation=w,variance=v)
    for k in (0,1):
        stub='B'+'CR'[k]+'_'
        for key,a in pieces.items():
            rows[stub+key]=100*(a[:,2]-a[:,k])/v[:,k]
        bias=cross[:,2,2]+cross[:,k,k]-cross[:,k,2]-cross[:,2,k]
        rows[stub+'bias2']=100*bias/v[:,k]
        rows[stub+'mse']=rows[stub+'variance']+rows[stub+'bias2']
    rows['RC_variance']=100*(v[:,1]/v[:,0]-1)
    assert len(rows)==13
    return rows,{k:x[0].tolist() for k,x in pieces.items()}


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
    gate=lambda h:all(table[f'B{m}_{f}']['hi']<h for m in 'CR' for f in ('variance','mse'))
    return dict(critical=c,seed=SEED,draws=draws,n=n,rows=table,half=gate(-50),reduced=gate(0))


def run(path):
    raw=path.read_bytes()
    data=json.loads(raw)
    assert data['part']=='formal' and data['methods']==['time','shuffle','balance']
    rows=data['rows']
    assert [v['index'] for v in rows]==list(range(976000,976096))
    args=[np.stack([v[k] for v in rows]) for k in ('self','other','order','dispersion','second')]
    values,pieces=measures(*args)
    return dict(source=sha256(raw).hexdigest(),actor=data['actor'],codes='CRB',pieces=pieces,
                **simultaneous(values))


if __name__=='__main__':
    result=run(Path(sys.argv[1]))
    with open(sys.argv[2],'x') as f:
        json.dump(result,f,allow_nan=False,sort_keys=True,indent=2)
        f.write('\n')
    print(result['critical'],result['reduced'],result['half'])
    for k,x in result['rows'].items():
        print(k,*(round(x[h],4) for h in ('point','lo','hi')))
