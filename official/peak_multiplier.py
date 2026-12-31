"""Choose two historical modifiers on fitting slots only. Estimate uncertainty over paired held slots."""
from pathlib import Path
import json,sys,itertools
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from peak_history import (ARCHIVE,BASE,BANK,STOP,K,FIRST,inputs,PARENT,digest,read,
                          network,schedule,value,bands,summary,adjust)
GRID=(.5,1.,2.,4.,8.)
PAIRS=(('any','base'),('run','base'),('trained','base'),('trained','any'),('trained','run'))
LABELS=('draw','step','variance')
SEED=1258802


def sample(task,score,band,bucket,code,length):
    assert code.shape==length.shape==(2,len(task))
    assert np.array_equal(task,band//10) and bucket.min()>=0 and bucket.max()<4
    assert np.isfinite(score).all() and score.min()>0 and score.max()<=1.
    assert (code>=0).all() and length.min()>0 and length.max()<=350
    assert np.array_equal(np.unique(task),np.arange(5))
    return dict(task=task,score=score,band=band,bucket=bucket,code=code,length=length)


def calc(d,scale,deriv=False,w=None):
    t,s,b,h=d['task'],d['score'],d['band'],d['bucket']
    f=(d['code']>0).mean(0)
    c=d['length'].mean(0)
    u=np.array([1.,*scale,1.])[h]
    assert len(scale)==2 and u.min()>0
    z=2*b+(h==3)
    def total(g,x):
        return np.bincount(g,weights=x)[g]
    if w is None:
        w=np.ones(len(t))
    p=.2*w/total(t,w)
    def avg(x):
        return total(t,w*x)/total(t,w)
    # Only redistribute the scored half of successful starts within each task/risk band.
    g=total(z,w*s)
    hmass=total(z,w*s*u)
    r=s*u*(g/hmass)
    assert np.allclose(total(z,w*r),g,rtol=1.e-11,atol=1.e-14)
    assert np.allclose(r[h==3],s[h==3],rtol=1.e-13,atol=0.)
    a=.5+.5*r/avg(s)
    q=p*a
    assert (a>=.5).all() and np.allclose(np.bincount(t,q),.2)
    mu=p@f
    cost=q@c
    draw=q@f
    second=p@(f/a)
    v=second-mu**2
    assert v>0 and cost>0 and np.isclose(q@(f/a),mu)
    stat=np.array([draw,draw/cost,cost*v])
    if not deriv:
        return stat
    # Influence in the empirical distribution of starts. All five task masses remain fixed.
    def slope(y,da):
        e=(a-.5)*da
        dlog=s/g-s*u/hmass
        dx=y-avg(y)-(s/avg(s)-1)*avg(e)+total(z,w*e)*dlog
        out=p*dx
        assert np.allclose(np.bincount(t,out),0.,atol=2.e-11)
        return out
    zero=np.zeros_like(f)
    dm=slope(f,zero)
    dd=slope(a*f,f)
    dc=slope(a*c,c)
    dv=slope(f/a,-f/(a*a))-2*mu*dm
    grad=np.column_stack((dd,(dd-dc*draw/cost)/cost,v*dc+cost*dv))
    details=dict(cost=cost,target=mu,qmax=(1/a).max(),share=np.bincount(h,q,minlength=4),
                 ratio=stat[2]/((p@c)*mu*(1-mu)),draw=draw,step=draw/cost,j=stat[2])
    return stat,grad,details


def fit(train):
    grid=[]
    for i,j in itertools.product(GRID,repeat=2):
        x=calc(train,(i,j))
        grid.append(dict(mult=[i,j],objective=x[2]))
    win=min(grid,key=lambda q:(q['objective'],sum(abs(np.log2(q['mult']))),q['mult']))
    return grid,win['mult']


def check(d,chosen,reps=10000):
    runs={'base':(1,1),'any':(2,2),'run':(1,2),'trained':chosen}
    table={}
    for name,scale in runs.items():
        stat,grad,m=calc(d,scale,True)
        if name!='trained':
            t,s,v,b=d['task'],d['score'],d['bucket'],d['band']
            hit=np.isin(v,([1,2] if name=='any' else [2] if name=='run' else []))
            ref=summary(t,adjust(s,b,v!=3,hit),d['code'],d['length'])
            for u,k in zip(('cost','target','qmax','ratio','draw','step'),
                           ('cost','target','max_w','ratio','drawn','per_step'),strict=True):
                np.testing.assert_allclose(m[u],ref[k],rtol=1.e-10,atol=1.e-13)
        table[name]=(stat,grad,m)
    rows=[]
    names=[]
    stats=[]
    for a,k in PAIRS:
        x,dx,_=table[a]
        y,dy,_=table[k]
        names.extend([a+'_'+k+'_'+m for m in LABELS])
        stats.extend([1.e4*(x[0]-y[0]),1.e6*(x[1]-y[1]),100*(x[2]/y[2]-1)])
        rows.extend([1.e4*(dx[:,0]-dy[:,0]),1.e6*(dx[:,1]-dy[:,1]),
                     100/y[2]*(dx[:,2]-x[2]/y[2]*dy[:,2])])
    mat=np.column_stack(rows)
    se=np.linalg.norm(mat,axis=0)
    live=se>1.e-10
    assert len(names)==15 and np.isfinite(mat).all()
    assert np.max(np.abs(np.array(stats)[~live]),initial=0.)<1.e-7
    rng=np.random.default_rng(SEED)
    maxima=[]
    if live.any():
        z=mat[:,live]/se[live]
        for j in range(0,reps,80):
            signs=rng.integers(2,size=(min(80,reps-j),len(z)),dtype=np.int8)*2-1
            maxima.extend(np.abs(signs@z).max(1))
    k=np.quantile(maxima,.95,method='higher') if maxima else 0.
    rows={t:dict(delta=x,se=s,interval=[x-k*s,x+k*s],live=ok)
          for t,x,s,ok in zip(names,stats,se,live,strict=True)}
    return dict(methods={t:q[2] for t,q in table.items()},seed=SEED,reps=reps,critical=k,tests=rows)


def cohorts(d):
    r=[]
    for k in range(4):
        a=d['bucket']==k
        r.append(dict(group=k,n=a.sum(),fail=(d['code'][:,a]>0).sum(1),steps=d['length'][:,a].sum(1)))
    return dict(n=len(d['task']),tasks=np.bincount(d['task']),counts=r)


def run(root):
    assert inputs(BASE)['start']==PARENT
    src=root/'peak125'/'visits125span.npz'
    proof=BASE/'peakAudit125formal.json'
    hist=BASE/'peakHistory125.json'
    a=json.loads(proof.read_bytes())
    ref=json.loads(hist.read_bytes())
    assert digest(proof)==ref['labels'] and digest(src)==ARCHIVE==ref['visits']
    _,all_y,h=read(root,'formal',a['version'],a['gpu'])
    assert a==h and a['proof']['policy']==PARENT
    p=root/'target20/pool62/shared.pt'
    assert digest(p)==BANK
    catalog=torch.load(p,weights_only=True,map_location='cpu')
    ids=schedule(catalog['cells'],'formal')[0].flatten().numpy()
    assert len(ids)==len(np.unique(ids))==245760 and FIRST==204800
    _,sha=network(root,100)
    assert sha==ref['score']
    risk=torch.load(root/'critical124/risk-128000.pt',weights_only=True,map_location='cpu')['scores'].numpy()
    assert risk.shape==(K,) and risk.dtype==np.float64
    with np.load(src,allow_pickle=False) as fl:
        cells=fl['cells']
        assert np.array_equal(cells,catalog['cells'].numpy())
        assert np.array_equal(cells[ids]%5,all_y['task'])
        g=bands(risk,cells%5)
        code,tick,length=fl['code'],fl['tick'],fl['length']
    assert np.array_equal(code>=0,(tick>=0)&(tick<=STOP)) and np.array_equal(code>=0,length>0)
    bucket=np.select([all_y['y']!=0,all_y['run'],all_y['any']],[3,2,1],0)
    def part(i):
        u=ids[i]
        ok=(code[:,u]>=0).all(0)
        h=u[ok]
        return sample(cells[h]%5,risk[h],g[h],bucket[i][ok],code[:,h],length[:,h])
    train=part(slice(0,FIRST))
    grid,chosen=fit(train)
    test=part(slice(FIRST,None))
    res=check(test,chosen)
    assert ref['held']['common']==len(test['task'])
    for k in ('base','any','run'):
        assert np.isclose(res['methods'][k]['ratio'],ref['held']['proposal'][k]['ratio'])
        assert np.isclose(res['methods'][k]['draw'],ref['held']['proposal'][k]['drawn'])
    return value(dict(train=cohorts(train),grid=grid,winner=chosen,held=cohorts(test),result=res,
                      archive=ARCHIVE,reference=digest(hist),score=sha,script=digest(Path(__file__))))


if __name__=='__main__':
    torch.set_num_threads(1)
    with threadpool_limits(limits=2):
        print(json.dumps(run(Path(sys.argv[1])),sort_keys=True,allow_nan=False))
