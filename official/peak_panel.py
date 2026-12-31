"""Frozen lists and sampling distributions. Outcomes retain the original action-end rule."""
import json,sys
from pathlib import Path
import torch
import numpy as np
from peak_head import network,hidden,scores,read,FIRST,METHODS,key,digest,BASE
from critical_coverage import top,groupmean,restore,value
from threadpoolctl import threadpool_limits
from peak_yield import study

ALT=('half_any','half_run')
FAMILY=[m+'_'+t for m in ALT for t in ('failure','contact')]


def proposal(block,v):
    assert v.shape==block.shape and np.all(np.isfinite(v)) and v.min()>=0
    size=np.bincount(block)
    total=np.bincount(block,v)
    assert (size==size[0]).all() and total.min()>0
    p=np.full(len(v),1/len(v))
    q=.5*p+.5*v/(total[block]*len(size))
    assert np.all(q>=.5*p) and np.isclose(q.sum(),1.)
    assert np.allclose(np.bincount(block,q),1/len(size))
    w=p/q
    assert np.all(w<=2.) and np.allclose(w*q,p,atol=1.e-17,rtol=1.e-13)
    return p,q,w


def efficiency(block,v,c):
    p,q,w=proposal(block,v)
    t=c['n'].astype(float)
    out=dict(max_w=w.max(),mean_w2=q@(w*w),cost=q@t,uniform_cost=p@t)
    for k,f in [('failure',c['y']!=0),('contact',c['contact']),('timeout',c['y']==2),
                ('hidden',c['any']&(c['y']==0))]:
        mu=float(p@f)
        mass=float(q@f)
        assert np.isclose(q@(w*f),mu)
        second=float(p@(w*f))
        var=second-mu*mu
        assert np.isclose(var,q@((w*f-mu)**2))
        out[k]=dict(target=mu,drawn=mass,variance=var,
                    ratio=var*(q@t)/(mu*(1-mu)*(p@t)) if 0<mu<1 else None)
    return out


def band(z,unit,block,seed=1250125,count=10000):
    """Sample only nonzero contributions explicitly. Inactive slots form an exact residual bin."""
    assert z.shape==(len(unit),len(FAMILY)) and count>1
    ids,inv=np.unique(unit,return_inverse=True)
    sums=np.zeros((len(ids),len(FAMILY)))
    np.add.at(sums,inv,z)
    groups=np.full(len(ids),-1,dtype=int)
    groups[inv]=block
    assert np.array_equal(groups[inv],block)
    base=sums.sum(0)
    total=np.zeros((count,len(FAMILY)))
    variance=np.zeros(len(FAMILY))
    rng=np.random.default_rng(seed)
    for j in np.unique(groups):
        a=sums[groups==j]
        m=len(a)
        assert m>=2
        live=a[np.any(a!=0,axis=1)]
        variance+=((a-a.mean(0))**2).sum(0)
        if not len(live):
            continue
        if len(live)==m:
            g=rng.multinomial(m,np.full(m,1/m),size=count)
        else:
            prob=np.r_[np.full(len(live),1/m),1-len(live)/m]
            g=rng.multinomial(m,prob,size=count)[:,:-1]
        total+=g@live
    se=np.sqrt(variance)
    valid=se>1.e-12
    if valid.any():
        pivot=np.abs(total[:,valid]-base[valid])/se[valid]
        k=float(np.quantile(pivot.max(1),.95,method='higher'))
    else:
        k=0.
    return dict(seed=seed,draws=count,units=len(ids),blocks=len(np.unique(block)),critical=k,
                items={name:dict(net=x,se=s,interval=[x-k*s,x+k*s],variable=bool(v))
                    for name,x,s,v in zip(FAMILY,base,se,valid,strict=True)})


def stats(v,c,u,b,seed):
    flags=dict(failure=c['y']!=0,contact=c['contact'],timeout=c['y']==2,
               hidden=c['any']&(c['y']==0),run=c['run']&(c['y']==0))
    assert np.all(~flags['contact']|flags['failure'])
    score={k:groupmean(v[k],u) for k in METHODS}
    mask={k:top(score[k],b) for k in METHODS}
    n=len(u)
    z=np.column_stack([(mask[k]-mask['base'])*flags[t] for k in ALT for t in ('failure','contact')])
    paired=band(z,u,b,seed)
    methods={}
    for k in METHODS:
        a=mask[k]
        base=mask['base']
        q=efficiency(b,score[k],c)
        table={}
        for j in range(-1,5):
            i=np.ones(n,bool) if j<0 else (c['task']==j)
            table[j]=dict(n=i.sum(),mass=a[i].sum(),turnover=np.maximum(a-base,0)[i].sum(),
                          labels={t:dict(n=(i&f).sum(),top=a[i&f].sum(),new=np.maximum(a-base,0)[i&f].sum(),
                                         lost=np.maximum(base-a,0)[i&f].sum()) for t,f in flags.items()})
        for label in ('failure','contact'):
            r=table[-1]['labels'][label]
            assert np.isclose(r['top']-base[flags[label]].sum(),r['new']-r['lost'])
            if k in ALT:
                assert np.isclose(paired['items'][k+'_'+label]['net'],r['new']-r['lost'])
        methods[k]=dict(table=table,proposal=q,minimum=score[k].min(),maximum=score[k].max())
    return dict(n=n,methods=methods,paired=paired,
                yield_check=study(b,score,c,u,methods,seed+5432))


def analyze(root):
    fitfile=BASE/'peakFit125.json'
    record=json.loads(fitfile.read_bytes())
    audit=BASE/'peakAudit125formal.json'
    raw=json.loads(audit.read_bytes())
    assert digest(audit)==record['archive'] and record['algorithm']==digest(BASE/'peak_head.py')
    x,c,r=read(root,'formal',raw['version'],raw['gpu'])
    assert raw==r and FIRST==record['n'] and key(x[:FIRST])==record['features']
    net,h=network(root,100)
    assert h==record['risk']
    path=root/'peak125'/('heads'+raw['version']+'.npz')
    assert record['sha']==digest(path)
    with np.load(path,allow_pickle=False) as f:
        w={k:torch.from_numpy(f[k]) for k in f.files}
    assert record['params']=={k:key(t) for k,t in w.items()}
    v=scores(*hidden(net,x[FIRST:]),w)
    test={k:a[FIRST:] for k,a in c.items()}
    assert len(v['base'])==40960
    main=stats(v,test,np.arange(40960),test['task'],1250125)
    obs,z,archive=restore(root)
    valid=dict(task=obs['task'],contact=obs['code']==1,any=obs['peak']>50,run=obs['run']>=2,
               y=np.select([obs['code']==0,obs['code']==4],[0,2],1),n=obs['frames'])
    tr=stats(scores(*hidden(net,z),w),valid,obs['unit'],obs['bank']*5+obs['task'],1251225)
    assert tr['n']==102400 and tr['paired']['units']==37530
    assert tr['methods']['base']['table'][-1]['labels']['failure']['n']==398
    return value(dict(primary=main,transfer=tr,fit=digest(fitfile),test=archive,scorer=digest(Path(__file__)),
                      paired_algorithm=digest(BASE/'peak_yield.py')))


if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        print(json.dumps(analyze(Path(sys.argv[1])),sort_keys=True,allow_nan=False))
