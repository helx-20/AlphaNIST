"""Influence diagnostics for a fixed learned ratio rule. No reranking or refits."""
import numpy as np

DROP=(1,3,5)


def change(x):
    """Rows are mean reference cost, variance, extra cost, and variance saved."""
    c,v,d,g=np.moveaxis(np.asarray(x,float),-1,0)
    assert np.isfinite(x).all() and (c>0).all() and (v>0).all() and (d>=0).all()
    return (v*d-(c+d)*g)/(c*v)


def omit_batch(cube):
    """Keep original stratum weights. Remove both ranks of the sampled batch."""
    t,n,p=cube.shape
    assert t==4 and p==4 and n>=2
    rows=cube.mean(1)
    return change(rows.mean(0)+(rows[:,None,:]-cube)/((n-1)*t))


def diagnose(cube,pairs,pop):
    """Pairs contain batch, rank, source, task, cost, signed gain and failure count."""
    a,n,p=cube.shape
    assert p==4 and a==4 and pairs.ndim==2 and pairs.shape[1]==7
    assert np.isfinite(pairs).all() and len(pairs)>max(DROP) and pop>0
    c,v,d,g=cube.mean((0,1))
    denom=2*n*a*pop
    dur,gain=pairs[:,4:6].T
    assert dur.min()>0 and np.isin(pairs[:,6],(-1,0,1,2)).all()
    np.testing.assert_allclose([d,g],pairs[:,4:6].sum(0)/denom,rtol=1.e-9,atol=1.e-12)
    total=float(change([c,v,d,g]))
    loo=omit_batch(cube)
    raw=gain.sum()
    order=np.argsort(-gain,kind='stable')
    terms=(v*dur-(c+d)*gain)/(denom*c*v)
    np.testing.assert_allclose(terms.sum(),total,atol=1.e-12)
    parts={}
    for code,label in [(-1,'unknown'),(0,'both_success'),(1,'one_failure'),(2,'both_failed')]:
        mask=pairs[:,6]==code
        if mask.any():
            parts[label]=dict(n=int(mask.sum()),d=float(dur[mask].sum()),
                              g=float(gain[mask].sum()),net=float(terms[mask].sum()))
    assert 'unknown' not in parts or len(parts)==1
    trim={}
    for k in DROP:
        keep=order[k:]
        dc=dur[keep].sum()/denom
        gc=gain[keep].sum()/denom
        trim[str(k)]=dict(net=float(change([c,v,dc,gc])),
                          retained=float(gain[keep].sum()/raw) if raw else None,
                          paid_cost=float(change([c,v,d,gc])))
    def record(j):
        batch,rank,src,task,cost,saved,fails=pairs[j]
        return dict(batch=int(batch),rank=int(rank),lane=int(src),task=int(task),cost=float(cost),
                    gain=float(saved),failures=None if fails<0 else int(fails),net=float(terms[j]))
    return dict(n=len(pairs),denominator=denom,reference=[float(c),float(v)],
                d=float(d),g=float(g),net=total,break_even=float(v/(c+d)),parts=parts,
                positive=int((gain>0).sum()),top=[record(j) for j in order[:5]],
                bottom=[record(j) for j in order[:-6:-1]],leave=loo.tolist(),
                lo=float(loo.min()),hi=float(loo.max()),trim=trim,
                nonnegative=int((loo>=0).sum()),nonpositive=int((loo<=0).sum()))
