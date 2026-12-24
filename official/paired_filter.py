"""Nested decisions on recorded pairs only. No estimates for unselected states."""
import numpy as np

SIZES=(12,8,4)
PSEUDO=64.
TYPES=('all','random','original','mismatch','net')


def features(p,value,age):
    x=np.c_[p,value,age].astype(float)
    assert np.isfinite(x).all() and x.ndim==2 and x.shape[1]==3
    assert np.all((x[:,0]>=0)&(x[:,0]<=1)&(x[:,2]>=32)&(x[:,2]<=128))
    return x


def cell(x,edges):
    assert len(edges)==3 and all(len(e)==v-1 for e,v in zip(edges,SIZES,strict=True))
    ix=tuple(np.searchsorted(e,x[:,i],side='left') for i,e in enumerate(edges))
    return np.ravel_multi_index(ix,SIZES)


def complete(event,birth,lo,hi):
    """Only complete lists with all starts in the same eligible window."""
    start,n=group_plan(event)
    ok=(birth>=lo)&(birth<=hi-350)
    whole=np.logical_and.reduceat(ok,start)
    return np.repeat(whole,n)


def fit(x,disagree,cost):
    """Within each risk bin apply a 64-observation prior to the finer cells."""
    assert len(x)==len(cost)==len(disagree)>0
    assert np.isin(disagree,(0,1)).all() and np.all((cost>0)&(cost<=318))
    edge=[np.quantile(v,np.arange(1,n)/n) for v,n in zip(x.T,SIZES,strict=True)]
    size=int(np.prod(SIZES))
    ids=cell(x,edge)
    n=np.bincount(ids,minlength=size)
    def smooth(y):
        sums=np.bincount(ids,weights=y,minlength=size)
        def marginal(a):
            return a.reshape(SIZES).sum((1,2))
        w=marginal(n)
        coarse=np.divide(marginal(sums),w,where=w>0,out=np.full(SIZES[0],float(y.mean())))
        baseline=np.repeat(coarse,size//SIZES[0])
        return ((sums+PSEUDO*baseline)/(n+PSEUDO)).tolist()
    return dict(edges=[a.tolist() for a in edge],counts=n.tolist(),
                mismatch=smooth(disagree),time=smooth(cost),total=len(x))


def predict(table,x):
    ids=cell(x,table['edges'])
    def lookup(name):
        return np.asarray(table[name])[ids]
    p,d=lookup('mismatch'),lookup('time')
    assert ((p>=0)&(p<=1)&(d>=1.-1.e-12)&(d<=318.+1.e-12)).all()
    return p,d,lookup('counts')


def group_plan(event):
    assert event.ndim==1 and len(event) and (np.diff(event)>=0).all()
    start=np.r_[0,np.flatnonzero(np.diff(event)!=0)+1]
    size=np.diff(np.r_[start,len(event)])
    assert (size>=1).all() and (size<=20).all()
    return start,size


def half(event,src,score):
    """Floor half per original allocation, stable ties by lane as in training."""
    start,size=group_plan(event)
    assert event.shape==score.shape==src.shape and np.isfinite(score).all()
    ix=np.lexsort((src,-score,event))
    rank=np.arange(len(event))-np.repeat(start,size)
    keep=np.empty(len(event),bool)
    keep[ix]=rank<np.repeat(size//2,size)
    np.testing.assert_array_equal(np.add.reduceat(keep.astype(int),start),size//2)
    return keep


def random_half(event,d,g):
    """First moments and covariance of two without-replacement sums."""
    start,n=group_plan(event)
    k=n//2
    gather=lambda y:np.add.reduceat(y,start)
    dev=gather(d*g)-gather(d)*gather(g)/n
    cov=k*(n-k)*dev/(n*np.maximum(n-1,1))
    return np.repeat(k/n,n),float(cov.sum())


def before(info):
    p=info['mass']/info['weight']
    v=info['once']*(1.-2.*p)+p*p*info['square']
    assert v>0 and info['base']>0 and 0<p<1
    return v,info['base']


def net_cost(v,c,d,g,cov=0.):
    return (d*v-(c+d)*g-cov)/(c*v)


def measure(data,model,pre,base):
    """The random rule uses exact expectations for cost, gain and their product."""
    z=data
    event,src,w=z['event'],z['source'],z['weight']
    d,cross=z['d'],z['cross']
    flag=z['flag']
    a,dur,bins=predict(model,z['x'])
    g=(w*w)*flag/4.
    estimate=(w*w)*a/4.
    prior_v,prior_c=before(pre)
    price=prior_v/prior_c
    v,c=before(base)
    random,cov=random_half(event,d,g)
    masks={'all':np.ones(len(event)),'random':random,
           'original':half(event,src,z['score']),
           'mismatch':half(event,src,estimate/dur),
           'net':half(event,src,estimate-price*dur)}
    assert tuple(masks)==TYPES
    change={}
    for name,u in masks.items():
        u=np.asarray(u,dtype=np.float64)
        dd=float(u@d)
        gg=float(u@g)
        cv=cov if name=='random' else 0.
        assert dd>0 and v>=gg>=0
        change[name]=dict(n=int(round(u.sum())),d=dd,g=gg,cov=cv,different=float(u@flag),
                          copy=float(u@z['copy']),cross=float(u@cross),pred_g=float(u@estimate),
                          pred_d=float(u@dur),missing=float(u@(bins==0)),
                          thin=float(u@(bins<32)),per10k=gg/dd*1.e4,adjusted=float(net_cost(v,c,dd,gg,cv)),
                          share=float(gg/v),overhead=float(dd/c),
                          overlap_original=float(u@masks['original'].astype(float)))
    assert len(set(z['n'] for k,z in change.items() if k!='all'))==1
    assert change['all']['d']<=base['extra']+1.e-6 and change['all']['n']<=base['split']
    assert change['all']['g']*4<=base['opposite_w2']+1.e-6
    assert change['all']['different']<=base['opposite']
    _,n=group_plan(event)
    return dict(available=len(n),odd=int((n%2).sum()),units=len(event),price=price,
                test_v=v,test_c=c,rows=change)
