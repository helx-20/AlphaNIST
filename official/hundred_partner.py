"""Post-hoc within-checkpoint comparisons. No slot identifier leaves this process."""
import sys,json
from pathlib import Path
import numpy as np
from return_times import files,check_slots,verify,digest
from hundred_panel import CODES,BASE,at

SCALED={88:('denseScaleCheck97all','u97',('plain','mildbag','backmild')),
        92:('twinScaleCheck97','v97',('plain','stayfresh','stayback')),
        100:('hundredScaleCheck103','v103',('plain','stayfresh','stayback'))}


def group(y,slots):
    # Both vectors are from ONE bank and task. Labels are success / safety / timeout.
    assert y.ndim==1 and y.shape==slots.shape and y.dtype.kind in 'iu' and slots.dtype.kind in 'iu'
    assert len(y)>0 and slots.min()>=0 and np.isin(y,range(3)).all()
    _,ix,n=np.unique(slots,return_inverse=True,return_counts=True)
    c=np.zeros((len(n),3),np.int64)
    np.add.at(c,(ix,y),1)
    np.testing.assert_array_equal(n,c.sum(1))
    ok=n>=2
    b=c[ok]
    # For every first trial take a uniform other trial, not a uniform pair among all pairs.
    pairs=(b[:,:,None]*(b[:,None,:]-np.eye(3,dtype=np.int64)) / (n[ok,None,None]-1)).sum(0)
    np.testing.assert_allclose(pairs.sum(1),b.sum(0),rtol=1e-12,atol=1e-10)
    assert (pairs>=0).all() and np.allclose(pairs.T,pairs)
    f=c[:,1:].sum(1)
    a=c[(f==1)&ok,1:].sum(0)
    s=c[~ok].sum(0)
    h=c[f>=2,1:].sum(0)
    np.testing.assert_array_equal(a+s[1:]+h,c[:,1:].sum(0))
    # Further split the repeat group between mixed and observed all-failure.
    allbad=c[(f==n)&ok,1:].sum(0)
    assert (h>=allbad).all()
    return np.r_[s,a,h,allbad,pairs.ravel(),len(n),ok.sum()]


def result(q):
    assert q.shape==(20,)
    a,b,c,d=[q[i:j].astype(int) for i,j in ((0,3),(3,5),(5,7),(7,9))]
    p=q[9:18].reshape(3,3)
    np.testing.assert_array_equal(q[:9],np.r_[a,b,c,d])
    both=float(p[1:,1:].sum())
    recovered=float(p[1:,0].sum())
    eligible=int(b.sum()+c.sum())
    assert abs(both+recovered-eligible)<1e-7
    assert d.sum()<=both+1e-7<=c.sum()+2e-7
    return dict(trials=round(float(a.sum()+p.sum())),slots=int(q[-2]),repeat_slots=int(q[-1]),
                failures=int(a[1:].sum()+eligible),singletons=a.tolist(),one_failure=b.tolist(),
                repeated_failures=c.tolist(),all_failed=d.tolist(),pairs=p.tolist(),
                eligible_failures=eligible,other_failed=both,other_clean=recovered,
                repeat_share=(both/eligible if eligible else None),
                one_only=int(a[1:].sum()+b.sum()))


def measure(y,slots):
    assert y.shape==slots.shape==(5,5,4096)
    z=np.where(y==4,2,np.minimum(y,1))
    assert y.dtype.kind in 'iu' and np.isin(y,range(5)).all()
    d=np.stack([[group(u,i) for u,i in zip(g,t,strict=True)] for g,t in zip(z,slots,strict=True)])
    full=result(d.sum((0,1)))
    assert full['trials']==102400 and full['slots']==37530 and sum(full['singletons'])==8383
    by=[result(row) for row in d.sum(0)]
    for i,x in enumerate(by):
        assert x['trials']==20480 and x['failures']==int((z[:,i]!=0).sum())
    return dict(**full,by_task=by)


def run(root,end,scaled=True):
    assert end in (88,92,96,100) and (end!=96 or not scaled)
    rows={}
    sources={}
    ix=None
    for small in range(1+int(scaled)):
        if small:
            f,prefix,names=SCALED[end]
            keys=['g78r3',*[prefix+t+str(end) for t in names]]
        else:
            f=f'hundredPoint{end}'
            keys=[BASE,*[at(end,t)[0] for t in CODES]]
        p=Path(f+'.json')
        raw=json.loads(p.read_bytes())
        verify(raw)
        sources[p.name]=digest(p)
        assert all(t in raw['order'] for t in keys) and len(set(keys))==4
        if not small:
            assert raw['order']==keys and raw['at']==end*1000
        for kind,key in zip(('S',*CODES),keys,strict=True):
            y,u=files(root,raw,key)
            check_slots(u)
            if ix is None:
                ix=u
            np.testing.assert_array_equal(ix,u)
            rec=measure(y,u)
            old=raw['totals'][key]
            assert rec['failures']==102400-old['success']
            assert [a['failures'] for a in rec['by_task']]==[20480-x for x in old['by_task']]
            rows[kind+str(small)]=dict(key=key,**rec)
    return dict(end=end,scaled=scaled,sources=sources,rows=rows)


if __name__=='__main__':
    assert sys.argv[3] in ('0','1')
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2]),bool(int(sys.argv[3]))),indent=2,allow_nan=False))
