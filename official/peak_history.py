"""Retrospective use of one already observed contact history in a finite collection of starts."""
from pathlib import Path
import json,sys
import torch
import numpy as np
from peak_labels import read,digest,FIRST,BASE,value,schedule
from peak_visits import inputs,STOP,PARENT,BANK,K
from critical_repeat import bands
from critical_coverage import network

ARCHIVE='7b79fe5e6733e42df85ce47ce6360b0c3759f0ca395da0fd32cf1863131c2098'


def adjust(score,band,success,peak):
    assert score.min()>0 and np.all(peak<=success)
    x=score.copy()
    x[peak]*=2
    a=band[success]
    scale=np.bincount(a,score[success])
    other=np.bincount(a,x[success])
    x[success]*=scale[a]/other[a]
    assert np.array_equal(x[~success],score[~success])
    assert np.allclose(np.bincount(band,x),np.bincount(band,score),rtol=1.e-12,atol=1.e-12)
    return x


def summary(task,score,code,length):
    assert code.shape==length.shape==(2,len(task))
    assert code.min()>=0 and length.min()>0 and length.max()<=350
    p=.2/np.bincount(task)[task]
    q=.5*p+.1*score/np.bincount(task,score)[task]
    w=p/q
    assert (w<=2.).all() and np.allclose(np.bincount(task,q),.2)
    f=(code>0).mean(0)
    c=length.mean(0)
    mu=p@f
    assert np.isclose(q@(w*f),mu)
    second=p@(w*f)
    assert np.isclose(second,(q@(w*w*f)))
    variance=(second-mu*mu)*(q@c)
    return dict(target=mu,drawn=q@f,per_step=q@f/(q@c),cost=q@c,
                ratio=variance/(mu*(1-mu)*(p@c)),max_w=w.max())


def compare(band,sig,clear,code):
    f=(code>0).astype(float)
    assert np.all(code>=0) and not (sig&clear).any()
    a=np.bincount(band,sig)
    b=np.bincount(band,clear)
    i=sig&(b[band]>0)
    w=clear*a[band]/np.maximum(1,b[band])
    assert np.isclose(w.sum(),i.sum())
    return dict(signal=sig.sum(),clear=clear.sum(),matched=i.sum(),blocks=np.unique(band[i]).size,
                seen=f[:,i].sum(1),safety=(code[:,i]==1).sum(1),comparison=f@w)


def panel(c,task,risk,b,code,time,span):
    good=(code>=0).all(0)
    assert np.array_equal(good,((time>=0)&(time<=STOP)).all(0))
    assert np.array_equal(span>0,code>=0)
    coverage=[]
    for label,i in [('all',task>=0),('failure',c['y']!=0),('nopeak',(c['y']==0)&~c['any']),
                    ('peak',(c['y']==0)&c['any']),('run',(c['y']==0)&c['run'])]:
        coverage.append(dict(label=label,starts=i.sum(),common=(i&good).sum(),
                             unavailable=(time[:,i]<0).sum(1),late=(time[:,i]>STOP).sum(1)))
    a=task[good]
    v=risk[good]
    ticks=time[:,good]
    y=code[:,good]
    u=span[:,good]
    hb=b[good]
    success=c['y'][good]==0
    no=success&~c['any'][good]
    comparisons={}
    proposals={'base':summary(a,v,y,u)}
    for name in ['any','run']:
        flag=success&c[name][good]
        mod=adjust(v,hb,success,flag)
        proposals[name]=summary(a,mod,y,u)
        comp={}
        for k in range(-1,5):
            idx=a>=0 if k<0 else a==k
            comp[k]=compare(hb[idx],flag[idx],no[idx],y[:,idx])
        comparisons[name]=comp
    return value(dict(n=len(task),common=good.sum(),common_tasks=np.bincount(a),
                    start_quantiles=np.quantile(ticks,[.5,.9,.99,1],axis=1,method='higher'),
                    coverage=coverage,comparisons=comparisons,proposal=proposals))


def run(root):
    meta=inputs(BASE)
    assert meta['start']==PARENT
    src=root/'peak125'/'visits125span.npz'
    assert digest(src)==ARCHIVE
    audit=BASE/'peakAudit125formal.json'
    a=json.loads(audit.read_bytes())
    _,v,r=read(root,'formal',a['version'],a['gpu'])
    assert r==a and r['proof']['policy']==PARENT
    p=root/'target20/pool62/shared.pt'
    assert digest(p)==BANK
    catalog=torch.load(p,weights_only=True,map_location='cpu')
    ids=schedule(catalog['cells'],'formal')[0].flatten().numpy()[FIRST:]
    assert len(ids)==40960 and len(np.unique(ids))==40960
    labels={k:q[FIRST:] for k,q in v.items()}
    _,h=network(root,100)
    risk=torch.load(root/'critical124/risk-128000.pt',weights_only=True,map_location='cpu')['scores'].numpy()
    assert risk.shape==(K,) and np.isfinite(risk).all() and risk.min()>0 and risk.max()<=1.
    with np.load(src,allow_pickle=False) as f:
        cells=f['cells']
        assert np.array_equal(cells,catalog['cells'].numpy())
        assert np.array_equal(cells[ids]%5,labels['task'])
        b=bands(risk,cells%5)
        main=panel(labels,cells[ids]%5,risk[ids],b[ids],f['code'][:,ids],f['tick'][:,ids],f['length'][:,ids])
    return dict(held=main,visits=ARCHIVE,labels=digest(audit),score=h,
                read=digest(BASE/'peak_visits.py'),analysis=digest(Path(__file__)))


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True,allow_nan=False))
