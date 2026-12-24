"""Fixed-suite contrasts for an individual trajectory, the two updated policies or all arms."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from adaptive_compare import get
from development_pairs import estimate
from five_banks import BANKS
from five_development import audit,five_log,summary
from fixed_five import STAMP,TASKS,verify
from global_suite import lanes
from grow_progress import same
from grow_suite import source as growth
from flat_suite import source as uniform
from long69_source import KINDS,key,device,source
from long_panel import indicators
from rank_sensitivity import draw
from replica_metric import check_slots
from span_restore import PARENT
from state_risk import digest

PREVIOUS=dict(moreplain='growplain',moretree='growtree',moreflat='even',span='adaptive')
METRICS=('clean','safety','timeout','by100')


def design(which,age):
    """List terms explicitly. Compare cooldown to the preceding policy within each arm."""
    group={'pair':KINDS[:2],'pool':KINDS[:3],'all':KINDS}.get(which,(which,))
    assert all(k in KINDS for k in group)
    assert len(group)==1 or age>=65000
    terms={}
    def pair(a,b):
        assert a!=b and a+'_minus_'+b not in terms
        terms[a+'_minus_'+b]={a:1,b:-1}
    for k in group:
        m=key(k,age)
        if k=='span':
            pair(m,'adaptive59')
        else:
            pair(m,PREVIOUS[k]+'64')
            pair(m,PREVIOUS[k]+'65')
        if age==69000:
            pair(m,key(k,68000))
    if len(group)>1:
        pair(key('moretree',age),key('moreplain',age))
    if 'moreflat' in group and len(group)>1:
        u=key('moreflat',age)
        for k in KINDS[:2]:
            m=key(k,age)
            pair(m,u)
            if age==69000:
                terms[k+'_relative_gain']={m:1,u:-1,PREVIOUS[k]+'65':-1,'even65':1}
    if which=='all':
        for k in KINDS[:3]:
            pair(key(k,age),key('span',age))
    names=list(dict.fromkeys(m for v in terms.values() for m in v))
    return group,names,terms


def previous(root,name):
    if name=='adaptive59':
        p,sha,log=get(59000)
        assert sha==PARENT
        return p,dict(sha=sha,log=log,age=59000)
    if name.startswith('grow'):
        return growth(root,name)
    if name.startswith('even'):
        return uniform(root,name)
    return source(root,name)


def confirm(out):
    proofs={}
    for m in out['order']:
        if m.startswith('grow'):
            f='grow'+m[-2:]+'.json'
        elif m.startswith('even'):
            f=m+'.json'
        elif m=='adaptive59':
            f='adaptiveFive59000.json'
        else:
            continue
        path=Path(f)
        ref=json.loads(path.read_bytes())
        if m!='adaptive59':
            same(out,ref,[m])
        else:
            assert verify(out)==verify(ref) and out['totals'][m]==ref['totals'][m]
            for x,y in zip(out['records'],ref['records'],strict=True):
                for field in ('models','logs'):
                    assert x[field][m]==y[field][m]
        proofs[f]=digest(path)
    return proofs


def assignment(name,seed,folder=Path('.')):
    """Require the actual two queued batches for the one single-GPU evaluation."""
    if name!='span67':
        return device(name,seed)
    assert seed in BANKS
    for tag,parent,seeds,sha in (
        ('a','g63vfreq68b',(8741,2454100,2454300),'2d1dc53e9e1b29e61b5fa501ba5a375b0fd60aab130601b917161fe80f431f13'),
        ('b','g63vspan67a',(2454000,2454200),'6b77bc8134dcacf54c48ac46f423b5f0e480676ab5cc865e8666677ad6325b7c')):
        p=folder/('g63vspan67'+tag+'.out')
        assert digest(p)==sha
        lines=p.read_text().splitlines()
        work=[f'span67-{s}' for s in seeds]
        assert lines[0].split()==['PENDING','1',parent,*work] and lines[-1]=='DONE'
        assert [s for s in lines if s.startswith('EVAL_VERIFIED ')]==[f'EVAL_VERIFIED five-{x} 1' for x in work]
    return 1


def collect(root,group,names,age):
    sources={m:previous(root,m) for m in names}
    train={m:v for m,(_,v) in sources.items()}
    baseline=None
    for k in group:
        anchor=PREVIOUS[k]+('59' if k=='span' else '64')
        for t in ([68000,69000] if age==69000 else [age]):
            now=train[key(k,t)]
            assert now['parent']==train[anchor]['sha'] and now['age']==t
            if k!='span':
                first=[v[0] for v in now['first']]
                if baseline is not None:
                    assert first==baseline
                baseline=first
    records=[]
    data={m:[] for m in names}
    slots=[]
    models={m:(m,v[0]) for m,v in sources.items()}
    for seed,stamp in BANKS.items():
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==stamp
        rec,raw,slot=audit(folder,seed,models)
        logs={}
        for m in names:
            r=rec['models'][m]
            assert r['sha']==train[m]['sha']
            logs[m]=five_log('original',m,seed,r,sources[m][0],train[m]['log'],folder)
            assert logs[m]['gpu']==assignment(m,seed),(m,seed,logs[m]['gpu'])
            data[m].append(lanes(folder/(m+'.json'),r,raw[m]))
        records.append(dict(**rec,logs=logs))
        slots.append(slot)
    out=dict(machine='original',at=age,order=names,tasks=list(TASKS),trials=102400,slots=37530,
             manifest=STAMP,records=records,training=train,totals=summary(records,names))
    verify(out)
    out['previous']=confirm(out)
    panel={m:indicators(*np.stack(a,axis=1)) for m,a in data.items()}
    slots=np.stack(slots)
    check_slots(slots)
    return out,panel,slots


def simultaneous(data,slots,results,labels,reps):
    diffs=[]
    for m in labels:
        rule=results[m]['coefficients']
        assert sorted(rule.values())==[-1,1]
        diffs.append(sum(c*data[k].astype(np.int8) for k,c in rule.items()))
    matrix=np.stack(diffs,axis=-1)
    observed=matrix.mean((0,1,2))*100.
    sample=draw(matrix,slots,reps)
    radius=float(np.percentile(np.abs(sample-observed).max(1),95))
    intervals={}
    for i,m in enumerate(labels):
        np.testing.assert_allclose(results[m]['macro']['pp'],observed[i],atol=1.e-10,rtol=0)
        np.testing.assert_allclose(results[m]['macro']['interval'],np.percentile(sample[:,i],[2.5,97.5]),atol=1.e-10,rtol=0)
        intervals[m]=[float(observed[i]-radius),float(observed[i]+radius)]
    return dict(labels=labels,metric='clean',radius=radius,intervals=intervals)


def analyze(panel,slots,rules,reps,which,age):
    n={m:{k:int(v.sum()) for k,v in a.items()} for m,a in panel.items()}
    out={}
    for k in METRICS:
        values={m:v[k] for m,v in panel.items()}
        out[k]=estimate(values,slots,rules,reps)
        for label,terms in rules.items():
            assert out[k][label]['net']==sum(c*n[m][k] for m,c in terms.items())
    for label in rules:
        for field in ('net','by_task','by_bank'):
            z=sum(np.asarray(out[k][label][field]) for k in ('clean','safety','timeout'))
            assert not z.any()
    bands={}
    if which in ('pool','all') and age==69000:
        clean={m:v['clean'] for m,v in panel.items()}
        for title,suffix in [('versus_uniform','moreflat69'),('own_earlier_endpoint',None)]:
            labels=[k+'69_minus_'+(suffix or PREVIOUS[k]+'65') for k in KINDS[:2]]
            bands[title]=simultaneous(clean,slots,out['clean'],labels,reps)
    return dict(counts=n,pairs=out,simultaneous=bands,bootstrap=reps)


def run(root,which,age,reps=5000):
    group,names,terms=design(which,age)
    report,panel,slots=collect(root,group,names,age)
    result=analyze(panel,slots,terms,reps,which,age)
    assert all(report['totals'][m]['success']==v['clean'] for m,v in result['counts'].items())
    return dict(**report,**result,group=list(group))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])),indent=2,allow_nan=False))
