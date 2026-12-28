"""Cross-tabulate failures at two inference noise levels, using the same model and evaluation slots."""
from pathlib import Path
import json,sys
import numpy as np
from hundred_partner import files,digest,verify,check_slots,BASE,CODES,at,SCALED


def one(a,b,ids):
    assert a.shape==b.shape==ids.shape and a.ndim==1 and a.size>0
    assert ids.dtype.kind in 'iu' and ids.min()>=0
    assert a.dtype.kind in 'ibu' and b.dtype.kind in 'ibu'
    assert np.isin(a,[0,1]).all() and np.isin(b,[0,1]).all()
    _,k,n=np.unique(ids,return_inverse=True,return_counts=True)
    a=a.astype(np.int64)
    b=b.astype(np.int64)
    x=np.bincount(k,weights=a).astype(np.int64)
    y=np.bincount(k,weights=b).astype(np.int64)
    common=np.bincount(k,weights=a*b).astype(np.int64)
    ok=n>=2
    alt=x*y-common
    assert np.all((alt>=0)&(alt<=np.minimum(x,y)*(n-1)))
    joint=np.stack([np.ones_like(x),n,x,y,common,np.where(ok,alt/np.maximum(n-1,1),0.)],axis=-1)
    out=np.zeros((2,3,3,6))
    np.add.at(out,(ok.astype(np.int64),np.minimum(x,2),np.minimum(y,2)),joint)
    np.testing.assert_allclose(out.sum((0,1,2))[:5],[len(n),len(k),a.sum(),b.sum(),a@b])
    return out


def summary(t):
    assert t.shape==(2,3,3,6)
    total=t.sum(0)
    assert not (t[0,2,:,:].any() or t[0,:,2,:].any())
    vals=total.sum((0,1))
    m=t[1].sum((0,1))
    hit0=total[2,:,0].sum()
    hit1=total[:,2,0].sum()
    lost0=total[:2,:,3].sum()
    distinct=m[5]
    assert 0<=distinct<=min(m[2:4])+1.e-8
    assert abs(total[2,:,3].sum()+lost0-vals[3])<1e-8
    return dict(trials=int(vals[1]),slots=int(vals[0]),native=int(vals[2]),scaled=int(vals[3]),
                groups=t.tolist(),repeat=[int(hit0),int(hit1),int(total[2,2,0])],
                by_native=total[:,:,3].sum(1).astype(int).tolist(),
                hypothetical_remaining=int(lost0),
                eligible_scaled=int(m[3]),same_failure=int(m[4]),other_failure=float(distinct),
                singleton_scaled=int(vals[3]-m[3]))


def run(root,age):
    assert age in SCALED
    name=Path(f'hundredPartner{age}.json')
    earlier=json.loads(name.read_bytes())
    assert earlier['end']==age and earlier['scaled']
    target=Path(f'hundredPoint{age}.json')
    f,prefix,names=SCALED[age]
    small=Path(f+'.json')
    panels=[]
    for p in (target,small):
        assert digest(p)==earlier['sources'][p.name]
        data=json.loads(p.read_bytes())
        verify(data)
        panels.append(data)
    for x,y in zip(*(p['records'] for p in panels),strict=True):
        assert all(x[k]==y[k] for k in ('seed','initial','bank'))
    out={}
    for label,l,r in zip(('S',*CODES),[BASE,*[at(age,u)[0] for u in CODES]],
                          ['g78r3',*[prefix+x+str(age) for x in names]],strict=True):
        v=earlier['rows'][label+'0']
        w=earlier['rows'][label+'1']
        assert l==v['key'] and r==w['key']
        a,i=files(root,panels[0],l)
        b,j=files(root,panels[1],r)
        check_slots(i)
        np.testing.assert_array_equal(i,j)
        ar=np.stack([[one(x>0,y>0,z) for x,y,z in zip(g,h,k,strict=True)]
                     for g,h,k in zip(a,b,i,strict=True)])
        d=summary(ar.sum((0,1)))
        assert d['slots']==37530 and d['trials']==102400
        assert d['native']==v['failures'] and d['scaled']==w['failures']
        assert d['eligible_scaled']==w['eligible_failures']
        assert int(ar[:,:,:,2,:,2].sum())==sum(v['repeated_failures'])
        assert int(ar[:,:,:,:,2,3].sum())==sum(w['repeated_failures'])
        d['by_task']=[summary(x) for x in ar.sum(0)]
        out[label]=d
    return dict(end=age,inputs={name.name:digest(name),**earlier['sources']},rows=out)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))
