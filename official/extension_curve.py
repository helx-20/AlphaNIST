"""Paired development curve from the stored short screen through the fixed 59k endpoint."""
from pathlib import Path
import json
import sys

import numpy as np

from action_tail import aggregate
from extension_source import selected
from five import TASKS
from guard import limits
from joint_compare import verified
from light_curve import info
from light_report import checkpoint,STEPS
from search_outcomes import read,pair
from search_scoring import audit,contrasts
from search_trial import Trial
from state_risk import digest


def indices(n):
    """Score the primary endpoint as soon as available without substituting any other point."""
    if n=='terminal':
        return (1,6)
    if type(n) is not int or not 1<=n<=6:
        raise ValueError('expected terminal or a cumulative count from 1 to 6')
    return tuple(range(1,n+1))


def changes(ys,slots,n,*,reps=5000):
    """Reuse identical cluster draws for endpoints and within-trial changes of the gap."""
    assert set(ys)=={'start',*(f'{a}{j}' for j in indices(n) for a in ('c','m'))}
    assert all(v.shape==slots.shape and np.isin(v,[0,1]).all() for v in ys.values())
    y={k:v.astype(float) for k,v in ys.items()}
    cols={}
    for i in indices(n):
        a,b=y[f'c{i}'],y[f'm{i}']
        cols[f'gap{i}']=b-a
        cols[f'ordinary{i}']=a-y['start']
        cols[f'method{i}']=b-y['start']
        if i>1:
            cols[f'ordinary_change{i}']=a-y['c1']
            cols[f'method_change{i}']=b-y['m1']
            # The pair of differences lies in [-2,2]. Restore its original scale below.
            cols[f'gap_change{i}']=(b-a-cols['gap1'])/2.
    raw=contrasts(np.stack(list(cols.values()),axis=-1)[None],slots[None],list(cols),reps=reps)
    for key,r in raw.items():
        if key.startswith('gap_change'):
            for entry in r.values():
                entry['pp']*=2
                entry['interval']=[2*v for v in entry['interval']]
    for i in indices(n)[1:]:
        for k in raw['gap1']:
            a=raw[f'gap{i}'][k]['pp']-raw['gap1'][k]['pp']
            b=raw[f'method_change{i}'][k]['pp']-raw[f'ordinary_change{i}'][k]['pp']
            assert abs(a-b)<1.e-10 and abs(a-raw[f'gap_change{i}'][k]['pp'])<1.e-10
    return raw


def models(screen,training,n):
    assert screen['nomination']==training['method'] and training['smoke']['passed']
    name,model,meta=info('start',0)
    sources={'start':(name,model)}
    metadata={'start':meta}
    for label,method in [('c','ordinary'),('m',training['method'])]:
        r=training['training'][method]
        assert r['updates']==6000 and r['total']['steps']==6000*STEPS
        prior=screen['training'][method]
        stage=r['stage']
        assert stage['start']==prior['model']['sha']
        for i in indices(n):
            t=Trial(method,66,1000) if i==1 else Trial(method,68,5000,1000)
            tag=f'{label}{i}'
            iteration=53000+i*1000
            stem=f'{t.stem}-{iteration}'
            log=Path(t.stem+'.log')
            assert digest(log)==(prior if i==1 else stage)['log']
            path=verified(log,iteration,offset=t.offset)
            state=checkpoint(path,i*1000,0.)
            assert r['trace'][i*5-1]['sha']==state['sha']
            logs=Path('quick-'+stem+'.log').read_text().splitlines()
            assert logs.count(f'EVAL_VERIFIED {t.stem} {iteration}')==1
            assert sum(s.startswith('EVAL_DONE 2560 ') for s in logs)==8
            sources[tag]=(stem,path)
            metadata[tag]=state
    return sources,metadata


def run(root,training_file,n):
    training=json.loads(training_file.read_text())
    stamp=training['lock']
    screen=selected(root/'target20',stamp)
    folder=root/'validation8741'
    sources,meta=models(screen,training,n)
    reference,ys,slots=audit(folder,8741,sources)
    assert reference['bank']==screen['evaluation']['bank']==training['bank']
    for k,r in [('start','start'),('c1','ordinary'),('m1',training['method'])]:
        assert reference['models'][k]==screen['evaluation']['models'][r]
    stats=changes(ys,slots,n)
    for k,r in [('gap1',training['method']+'_minus_ordinary'),('ordinary1','ordinary_minus_start'),
                ('method1',training['method']+'_minus_start')]:
        for task,v in stats[k].items():
            assert v==screen['paired'][r][task]
    raw={}
    tails={}
    for key,(stem,_) in sources.items():
        raw[key]=read(folder,stem,reference,key)
        assert np.array_equal(raw[key][2],slots)
        if key!='start':
            trials=json.loads((folder/(stem+'.json')).read_text())['trials']
            tails[key]=aggregate(trials,meta['start']['std'][:7],meta[key]['std'][:7],
                                 limits('cpu',.9).tolist())
            assert abs(tails[key]['rates']['actual'][7]-reference['models'][key]['common_limit_rate'])<1.e-10
    points=[]
    for i in indices(n):
        c,m=f'c{i}',f'm{i}'
        paired=pair(raw[c],raw[m])
        for k,v in [('macro',paired['all']),*paired['tasks'].items()]:
            assert abs(v['through']['375']['pp']-stats[f'gap{i}'][k]['pp'])<1.e-10
        points.append(dict(iteration=53000+i*1000,steps=STEPS*i*1000,ordinary=c,method=m,
                           switches=paired,primary=i==6))
    return dict(lock=stamp,training=digest(training_file),method=training['method'],tasks=list(TASKS),
                complete=n==6,development=True,reference=reference,telemetry=meta,action_tails=tails,
                contrasts=stats,points=points)


if __name__=='__main__':
    n='terminal' if sys.argv[3]=='terminal' else int(sys.argv[3])
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2]),n),indent=2,allow_nan=False))
