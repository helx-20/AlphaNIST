"""Paired variance changes and mean displacements for M and MR, conditional on the donor archives."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np

SEED=982064
NAMES=('sweep','first','update')
ARMS=('M','MR')


def means(x):
    total=x.sum(0,keepdims=True)
    return np.concatenate([total/len(x),(total-x)/(len(x)-1)])


def moments(rows):
    n=len(rows)
    d,o,s,w=[np.array([v[k] for v in rows],float) for k in ('self','other','shuffle','order')]
    assert n>=4 and d.shape==o.shape==(n,3,2,2) and s.shape==w.shape==(n,2)
    assert np.isfinite(d).all() and np.isfinite(o).all() and np.isfinite(s).all() and np.isfinite(w).all()
    assert s.min()>=0 and w.min()>=0
    swap=lambda a:a.swapaxes(-2,-1)
    np.testing.assert_allclose(d,swap(d),rtol=1e-11,atol=1e-13)
    total=o.sum(0,keepdims=True)
    np.testing.assert_allclose(total,swap(total),rtol=2e-10,atol=1e-11)
    across=np.concatenate([total/(n*(n-1)),(total-o-swap(o))/((n-1)*(n-2))])
    # Each update vector is the mean of the two restored permutations.
    var=np.diagonal(means(d)-across,axis1=-2,axis2=-1).copy()
    assert var.shape==(n+1,3,2) and var.min()>0
    q,u=means(s),means(w)
    var[:,2]+=u/2
    return var,across,q,u


def scores(var,cross,q,u):
    out={}
    absent=[]
    detail={}
    def delta(v):
        return v[:,1]-v[:,0]
    for j,k in ((0,'sweep'),(2,'update')):
        p=k+'_'
        g=cross[:,j]
        ref=g[:,0,0]
        alt=g[:,1,1]
        mixed=(g[:,0,1]+g[:,1,0])*.5
        shift=ref+alt-2*mixed
        v=var[:,j]
        detail[k]=v[0].tolist()
        out[p+'variance']=delta(v)/v[:,0]
        out[p+'error']=(delta(v)+shift)/v[:,0]
        out[p+'shift']=shift/v[:,0]
        out[p+'B']=ref
        out[p+'C']=mixed
        if ref.min()>0:
            out[p+'projection']=mixed/ref-1
            out[p+'orthogonal']=(alt-mixed*mixed/ref)/v[:,0]
        else:
            absent.extend([p+'projection',p+'orthogonal'])
        if j==0:
            full=v
            offset=shift
    first=full+q
    realized=var[:,1]
    detail.update(mini=first[0].tolist(),permuted=realized[0].tolist(),shuffle=q[0].tolist(),
                  order=u[0].tolist(),remainder=(var[0,2]-u[0]).tolist())
    out['mini_variance']=delta(first)/first[:,0]
    out['mini_error']=(delta(first)+offset)/first[:,0]
    out['mini_permuted']=delta(realized)/realized[:,0]
    out['mini_shuffle']=delta(q)/first[:,0]
    out['update_order']=delta(u)/var[:,2,0]
    out['update_remainder']=delta(var[:,2]-u)/var[:,2,0]
    np.testing.assert_allclose(out['update_variance'],out['update_order']+out['update_remainder'],atol=1e-12)
    np.testing.assert_allclose(out['mini_variance'],out['sweep_variance']*full[:,0]/first[:,0]+out['mini_shuffle'],atol=1e-12)
    assert len(out)+len(absent)==20
    return out,absent,detail


def simultaneous(scores,absent,seed=SEED,boots=10000):
    labels=list(scores)
    x=np.stack(list(scores.values()),1)
    assert np.isfinite(x).all() and len(labels)+len(absent)==20
    n=len(x)-1
    l=x[1:]
    psi=(n-1)*(l.mean(0)-l)
    scale=np.linalg.norm(psi,axis=0)
    se=scale/np.sqrt(n*(n-1))
    assert (scale>0).all()
    mult=np.random.default_rng(seed).standard_normal((boots,n))
    z=mult@(psi/scale)
    c=float(np.quantile(np.abs(z).max(axis=1),.95))
    items={}
    for key,point,error in zip(labels,x[0],se,strict=True):
        items[key]=dict(point=float(point),se=float(error),lo=float(point-c*error),hi=float(point+c*error))
    gate={}
    for k in ('sweep','mini','update'):
        upper=max(items[k+'_'+a]['hi'] for a in ('variance','error'))
        gate[k]=dict(improves=upper<0,halves=upper<-.5)
        if k!='mini':
            gate[k]['direction']=k+'_projection' in items and min(items[k+'_'+b]['lo'] for b in 'BC')>0
    return dict(seed=seed,boots=boots,family=20,paired=n,critical=c,missing=absent,items=items,gate=gate)


def coverage(warm,rows):
    result=[]
    for rank,x in enumerate(warm):
        m=[y['cards'][rank]['MR'] for y in rows]
        direct=[y['cards'][rank]['M'] for y in rows]
        assert len({t['coin'] for t in [x,*m]})==len(m)+1
        assert all(t['loaded']==x['frozen'] for t in m)
        assert all(p['first_rng']==q['first_rng'] and p['action']==q['action'] and p['initial']==q['initial']
                   for p,q in zip(m,direct,strict=True))
        a={k:sum(t[k] for t in m) for k in ('available','from_warm','from_batch','left')}
        b={k:sum(t['recovery'][k] for t in m) for k in ('count','offset_sum','entered','back_to_regular')}
        assert b['count']==a['from_warm']+a['from_batch']==b['entered']+a['left']
        def segments(v):
            return np.sum([t['segment'] for t in v],0).tolist()
        result.append(dict(rank=rank,frozen=x['frozen'],slots=x['valid'],donor_starts=x['starts'],
            donor_restarts=x['recovery']['count'],clock=b['offset_sum']/b['count'],
            error=max(t['recovery']['max_error'] for t in [x,*m]),M=segments(direct),MR=segments(m),
            M_starts=sum(t['starts'] for t in direct),MR_starts=sum(t['starts'] for t in m),**a,**b))
    return result


def analyze(path):
    raw=path.read_bytes()
    r=json.loads(raw)
    assert r['part']=='formal' and tuple(r['labels'])==NAMES and tuple(r['methods'])==ARMS
    assert r['size']==1749136 and r['actor']=='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
    assert r['network']=='5906283a449a8fc50caaf5ca09cc375e2c3592829543d05c9301b6f9e82c562a'
    rows=r['rows']
    assert [x['index'] for x in rows]==list(range(982000,982064))
    assert len(r['warm'])==2 and all(x['index']==981980 and x['ticks']==16384 for x in r['warm'])
    out,missing,levels=scores(*moments(rows))
    stats=simultaneous(out,missing)
    stats.update(source=sha256(raw).hexdigest(),levels=levels,coverage=coverage(r['warm'],rows))
    return stats


if __name__=='__main__':
    inp,dst=sys.argv[1:]
    out=analyze(Path(inp))
    with open(dst,'x') as f:
        json.dump(out,f,sort_keys=True,allow_nan=False,indent=1)
        f.write('\n')
    print(out['critical'],out['gate'])
    for key,e in out['items'].items():
        print(key,' '.join(f'{e[k]:+.6g}' for k in ('point','lo','hi')))
