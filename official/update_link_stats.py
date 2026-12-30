"""Nested leave-one centered prediction of the realized policy update using one nonnegative slope."""
from pathlib import Path
from hashlib import sha256
import numpy as np
import json,sys

def matrix(d,n):
    ix=np.tril_indices(n)
    q=np.empty((n,n))
    q[ix]=q[(ix[1],ix[0])]=d
    assert np.isfinite(q).all()
    return q


def predict(a,b,c,u):
    """a = x Gram, b = symmetrized xy Gram, c = y Gram and u = squared order gap/2."""
    n=len(u)
    assert a.shape==b.shape==c.shape==(n,n) and np.isfinite(u).all() and n>=4 and min(u)>=0
    def center(k):
        return k.diagonal()-2*k.mean(1)+k.mean()
    x,d,y=[center(k) for k in (a,b,c)]
    assert x.min()>-1e-10*x.max() and y.min()>-1e-10*y.max()
    np.testing.assert_array_less(d*d,x*y+1e-10*x.max()*y.max())
    r=n/(n-1)
    denom=x.sum()-r*x
    assert denom.min()>0 and y.sum()>0
    slope=np.maximum(0.,(d.sum()-r*d)/denom)
    base=y.sum()*r*r
    after=(y-2*slope*d+slope*slope*x).sum()*r*r
    extra=u.sum()/2
    assert after>=-1e-11*base
    return dict(single=1.-(after+extra)/(base+extra),average=1.-after/base,variance=x.sum()/(n-1),
                base=base/n,order=extra/n,sse=after/n,update=y.sum()/(n-1)+u.mean()/2,
                global_scale=max(0.,d.sum()/x.sum()),range=[slope.min(),slope.max()])


def one(data,delete=-1):
    n=len(data['index'])
    ids=np.arange(n)!=delete
    stats={}
    display={}
    for m in data['methods']:
        d=data['rows'][m]
        a={k:matrix(v,n)[ids,:][:,ids] for k,v in d.items() if k!='order'}
        u=np.array(d['order'])[ids]
        row=display[m]={}
        for key in ('raw','scaled'):
            row[key]=predict(a[key],a[key+'_mixed'],a['y'],u)
            stats[m+'_'+key]=row[key]['single']
        stats[m+'_change']=row['scaled']['single']-row['raw']['single']
    return stats,display


def report(data,boots=10000):
    point,detail=one(data)
    n=len(data['index'])
    keys=list(point)
    leave=np.array([[z[k] for k in keys] for z in (one(data,j)[0] for j in range(n))],float)
    h=(n-1)*(leave.mean(0)-leave)
    norm=np.linalg.norm(h,axis=0)
    assert np.isfinite(norm).all() and norm.min()>0 and len(keys)==3*len(data['methods'])
    seed=data['index'][-1]+2
    z=np.random.default_rng(seed).standard_normal((boots,n))@(h/norm)
    c=float(np.quantile(np.abs(z).max(1),.95))
    items={}
    for key,e in zip(keys,norm/np.sqrt(n*(n-1)),strict=True):
        p=point[key]
        items[key]=dict(point=p,lo=p-c*e,hi=p+c*e,se=e)
    return dict(n=n,critical=c,seed=seed,boots=boots,family=len(keys),items=items,detail=detail)


def calculate(root,label):
    ident={'law':115,'pick':116}[label]
    gram=(root/f'{label}Transfer{ident}.json').read_bytes()
    d=json.loads(gram)
    src=(root/f'{label}Gram{ident}formal.json').read_bytes()
    checks=json.loads((root/f'{label}Results{ident}.json').read_bytes())
    assert sha256(src).hexdigest()==d['source']==checks['source']
    start=ident*10000+1000
    assert d['index']==list(range(start,start+96)) and d['methods']==json.loads(src)['methods']
    a=report(d)
    for pair,sub in checks['levels'].items():
        for j,m in enumerate(reversed(pair.split('_'))):
            t=a['detail'][m]['raw']
            np.testing.assert_allclose([t['variance'],t['update'],2*t['order']],
                                       [sub['sweep'][j],sub['update'][j],sub['order'][j]],rtol=1e-9,atol=1e-13)
    a.update(input=sha256(gram).hexdigest(),source=d['source'],methods=d['methods'])
    return a


if __name__=='__main__':
    print(json.dumps(calculate(Path(sys.argv[1]),sys.argv[2]),indent=1,sort_keys=True,allow_nan=False))
