"""Observed concentration of failure-row weights at the training slot, not gradient ESS."""
import numpy as np

SOURCE=('all','fresh','restarted')
EVENT=('all','early','rest')
WEIGHT=('loss','raw')


def pair(slot,second,weight,n):
    """Both halves use the entire task's slot universe, including zero entries."""
    assert type(n) is int and n>0
    assert slot.shape==second.shape==weight.shape and slot.ndim==1
    assert slot.dtype.kind=='i' and second.dtype==bool
    assert np.all((slot>=0)&(slot<n)) and np.all(weight>0) and np.isfinite(weight).all()
    a,b=[np.bincount(slot[ix],weights=weight[ix].astype('float64'),minlength=n)
         for ix in (~second,second)]
    u=a+b
    x,y=map(float,(a.sum(),b.sum()))
    assert np.isclose(u.sum(),weight.astype('float64').sum(),rtol=1e-12)
    xx,xy,yy,uu=map(float,(a@a,a@b,b@b,u@u))
    assert np.isclose(uu,xx+2*xy+yy,rtol=1e-12)
    assert np.isclose(x+y,u.sum(),rtol=1e-12)
    top=(n+99)//100
    p=float(np.partition(u,n-top)[n-top:].sum())
    shared=hit=None
    if x and y:
        shared=float(np.minimum(a/x,b/y).sum())
        hit=xy/(x*y)
        assert 0<=shared<=1+1e-12 and 0<=hit<=1+1e-12
    ess=(x+y)**2/uu if uu else None
    if ess is not None:
        assert 1-1e-10<=ess<=np.count_nonzero(u)*(1+1e-10)
    return dict(mass=x+y,left=x,right=y,square=uu,left2=xx,right2=yy,cross=xy,
                slots=int(np.count_nonzero(u)),ess=ess,top=top,top_share=p/(x+y) if x+y else None,
                overlap=shared,match=hit,both_slots=int(np.count_nonzero((a>0)&(b>0))))


def aggregate(task,data):
    n=len(task)
    assert n>0 and set(task.tolist())==set(range(5))
    size=np.bincount(task,minlength=5)
    local=np.zeros(n,dtype=np.int64)
    for j,r in enumerate(size):
        local[task==j]=np.arange(r)
    k=data['slot']
    assert k.ndim==1 and np.all((0<=k)&(k<n))
    for x in ('second','early','restarted'):
        assert data[x].shape==k.shape and data[x].dtype==bool
    for x in WEIGHT:
        assert data[x].shape==k.shape
    def one(j):
        take=task[k]==j if j<5 else np.ones(len(k),bool)
        nr=int(size[j]) if j<5 else n
        sub=local[k[take]] if j<5 else k
        e,r,b=[data[x][take] for x in ('early','restarted','second')]
        w={x:data[x][take] for x in WEIGHT}
        all_=np.ones(len(sub),bool)
        result={}
        for sn,src in zip(SOURCE,(all_,~r,r),strict=True):
            result[sn]={}
            for en,kind in zip(EVENT,(all_,e,~e),strict=True):
                idx=src&kind
                o=dict(failures=int(idx.sum()),second_count=int((idx&b).sum()))
                for key in WEIGHT:
                    o[key]=pair(sub[idx],b[idx],w[key][idx],nr)
                assert o['raw']['slots']==o['loss']['slots']
                result[sn][en]=o
        for s in SOURCE:
            check(result[s]['all'],[result[s][x] for x in EVENT[1:]])
        for h in EVENT:
            check(result['all'][h],[result[s][h] for s in SOURCE[1:]])
        return dict(n=nr,cells=result)
    out=[one(j) for j in range(6)]
    assert out[-1]['n']==sum(x['n'] for x in out[:5])
    for s in SOURCE:
        for h in EVENT:
            check(out[-1]['cells'][s][h],[v['cells'][s][h] for v in out[:5]],True)
    return out


def check(joint,parts,disjoint=False):
    for x in ('failures','second_count'):
        assert joint[x]==sum(v[x] for v in parts)
    for w in WEIGHT:
        for x in ['mass','left','right']+(['slots','both_slots','square','left2','right2','cross'] if disjoint else []):
            assert np.isclose(joint[w][x],sum(v[w][x] for v in parts),rtol=1e-11,atol=1e-12)
