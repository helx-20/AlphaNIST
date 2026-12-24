"""Do cooldown gains concentrate on the same pre-action high-risk decile? No model selection."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

import catalog_suite
import flat_suite
import grow_suite
import long69_source
from five_development import audit, five_log
from fixed_five import verify, STAMP, SEEDS
from global_suite import lanes
from replica_metric import check_slots
from score_bands import measure, scores, sample, interval
from state_risk import digest

# Within each tuple keep the uniform policy first. The original 59 and 65 endpoints are closed.
GROUPS={59:('flatplain','flowplain','flowtree'),65:('even','growplain','growtree'),
        69:('moreflat','moreplain','moretree')}
METHODS=('plain','tree')
BANDS=('high','other')


def select(last):
    assert last in GROUPS
    return {t:m for t,m in GROUPS.items() if t<=last}


def load_inputs(root,last):
    rows={}
    proofs={}
    sources={}
    totals={}
    stamp=None
    for end,methods in select(last).items():
        for t in (end-1,end):
            for i,m in enumerate(methods):
                name=m+str(t)
                if end==59:
                    file=f'catalog{t}.json'
                    src=catalog_suite.source
                elif end==65:
                    file=f'even{t}.json'
                    src=flat_suite.source if i==0 else grow_suite.source
                else:
                    file=f'long69{m}{t}.json'
                    src=long69_source.source
                path=Path(file)
                d=json.loads(path.read_bytes())
                assert d['at']==t*1000 and name in d['order']
                if stamp is None:
                    stamp=verify(d)
                assert stamp==verify(d)
                proofs[file]=digest(path)
                model,info=src(root,name)
                assert d['training'][name]==info and d['totals'][name]['sha']==info['sha']
                assert info['entropy_off']==(1000 if t==end else 0)
                assert info['entropy_on']==(end-1-{59:54,65:58,69:64}[end])*1000
                rows[name]=d['records']
                sources[name]=(model,info)
                totals[name]=d['totals'][name]['success']
    names={m:(m,v[0]) for m,v in sources.items()}
    panel={m:[] for m in names}
    slots=[]
    for i,seed in enumerate(SEEDS):
        folder=root/'fiveBanks'/str(seed)
        rec,labels,ids=audit(folder,seed,names)
        assert all(rec[k]==v for k,v in stamp[i].items())
        for m in names:
            record=rec['models'][m]
            assert record==rows[m][i]['models'][m]
            path,info=sources[m]
            assert five_log('original',m,seed,record,path,info['log'],folder)==rows[m][i]['logs'][m]
            y=lanes(folder/(m+'.json'),record,labels[m])[0]
            panel[m].append(y)
        slots.append(ids)
    slots=np.stack(slots)
    check_slots(slots)
    panel={k:np.stack(v) for k,v in panel.items()}
    for k,v in panel.items():
        assert v.shape==slots.shape and int((v==0).sum())==totals[k]
    w,origin=scores(root,json.loads(Path('catalog59.json').read_bytes()),slots)
    prior=Path('scoreBands63r0.json')
    data=json.loads(prior.read_bytes())
    assert origin==data['proof'] and data['report']==proofs['catalog59.json']
    proofs[prior.name]=digest(prior)
    return panel,slots,w['global'],origin,proofs,totals,data


def subtraction(a,b):
    """b-a in raw counts and per 10,000. A positive value is relative improvement."""
    out={k:b[k]-a[k] for k in ('net','per_10k','less_safety','less_timeout')}
    out['by_task']=np.subtract(b['by_task'],a['by_task']).tolist()
    assert abs(out['net']-out['less_safety']-out['less_timeout'])<1.e-8
    assert abs(out['net']-sum(out['by_task']))<1.e-8
    return out


def describe(pair,w):
    assert pair.shape==(2,2,*w.shape)
    groups={}
    for key,q in [('high',w),('other',1-w),('whole',np.ones_like(w))]:
        a,b=[measure(v[None],q) for v in pair]
        groups[key]=dict(before=a,after=b,change=subtraction(a,b))
    for stage in ('before','after','change'):
        for metric in ('net','less_safety','less_timeout','by_task'):
            a,b,c=[g[stage][metric] for g in groups.values()]
            np.testing.assert_allclose(np.add(a,b),c,atol=1.e-8,rtol=0)
    # First take method minus uniform. Then take the change from before to after.
    y=(pair==0).astype(np.int8)
    gain=y[:,1]-y[:,0]
    delta=gain[1]-gain[0]
    assert delta.sum()==groups['whole']['change']['net']
    return groups,delta


def analyze(panel,slots,w,last,reps=5000):
    assert w.shape==slots.shape and w.min()>=0 and w.max()<=1
    assert np.isclose(w.mean(),.1,atol=1.e-12,rtol=0)
    parts=[w]
    results={}
    keys=[]
    for end,arms in select(last).items():
        for method,m in zip(METHODS,arms[1:],strict=True):
            key=method+str(end)
            names=[[arms[0]+str(t),m+str(t)] for t in (end-1,end)]
            y=np.stack([[panel[k] for k in group] for group in names])
            row,delta=describe(y,w)
            parts.extend([w*delta,(1-w)*delta])
            keys.append(key)
            results[key]=dict(end=end,method=method,names=names,groups=row)
    # Draw all stages together, retaining the original per-bank and per-task weights.
    z=sample(np.stack(parts,-1),slots,reps)
    mass=z[:,0]
    assert np.all((mass>0)&(mass<1))
    gaps=[]
    means=[]
    for i,key in enumerate(keys):
        r=results[key]
        x=10000*z[:,1+2*i]/mass
        y=10000*z[:,2+2*i]/(1-mass)
        high,other=[r['groups'][band]['change'] for band in BANDS]
        high['ci_10k']=interval(x)
        other['ci_10k']=interval(y)
        gap=high['per_10k']-other['per_10k']
        r['gap_10k']=gap
        r['individual']=interval(x-y)
        gaps.append(x-y)
        means.append(gap)
    radius=float(np.percentile(np.max(abs(np.stack(gaps,1)-np.array(means)),1),95))
    for k in keys:
        point=results[k]['gap_10k']
        results[k]['simultaneous']=[point-radius,point+radius]
    return dict(reps=reps,family=keys,radius=radius,results=results)


def run(root,last):
    panel,slots,w,origin,proofs,totals,prior=load_inputs(root,last)
    out=analyze(panel,slots,w,last)
    first=out['results']['plain59']['groups']
    assert first['whole']['after']==prior['overall']
    for key in BANDS:
        assert first[key]['after']==prior['groups']['global'][key]
    return dict(last=last,manifest=STAMP,files=proofs,source=origin,totals=totals,**out)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))
