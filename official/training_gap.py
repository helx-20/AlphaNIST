"""Use terminal episodes for both train and evaluation. Track macro and pooled rates separately."""
from ast import literal_eval
from pathlib import Path
import json
import sys

import numpy as np
import torch

from fixed_five import STAMP,TASKS,verify
from joint_compare import verified
from light_curve import info
from light_report import checkpoint
from search_scoring import audit
from search_trial import Trial
from state_risk import digest
from training_law import METHODS


ROOT=Path(__file__).parent


def rate(x):
    """Five tasks by three mutually exclusive outcomes, with optional fractional mass."""
    x=np.asarray(x)
    d=x.sum(1)
    assert x.shape==(5,3) and np.isfinite(x).all() and (d>0).all() and (x>=0).all()
    v=x/d[:,None]
    return dict(task_rates=v[:,0].tolist(),macro=float(v[:,0].mean()),pooled=float(x[:,0].sum()/x.sum()),
                safety=float(v[:,1].mean()),timeout=float(v[:,2].mean()),mass=x.sum(0).tolist())


def recount(rows):
    n,d,c,s,f=rows.T
    assert ((0<=c)&(c<=f)&(c+s<=d)&(f<=c+s)).all()
    assert (n>=d).all()
    return np.stack((c,s,d-c-s),1)


def windows(log,record):
    assert digest(log)==record['log'] and record['solver_faults']==0
    v=log.read_text().splitlines()
    def events(tag):
        a=[s.split(' ',2) for s in v if s.startswith(tag+' ')]
        assert [int(t) for _,t,_ in a]==list(range(3200,32*record['updates']+1,3200))
        return [literal_eval(r) for _,_,r in a]
    raw=np.array(events('FIVE_WINDOW'))
    risk=events('RISK_WINDOW')
    assert raw.shape==(len(risk),5,5) and np.array_equal(raw,raw.astype(np.int64))
    assert (raw[:,:,0].sum(1)==26214400).all()
    raw=raw.astype(np.int64)
    assert record['total']['steps']==int(raw[:,:,0].sum())
    assert np.array_equal(raw.reshape(-1,10,5,5).sum(1),[a['task_counts'] for a in record['intervals']])
    weights=np.array([[t['weighted_failed'] for t in row] for row in risk])
    assert np.array_equal(np.array([[t['failed'] for t in row] for row in risk]),raw[:,:,1]-raw[:,:,2])
    return raw,weights


def match(raw,weights,laws):
    out={}
    for k,n in [('all_closed',len(raw)),('last100_closed',1)]:
        c=recount(raw[-n:].sum(0))
        out[k]=dict(raw=rate(c))
        if laws is not None:
            block=laws[k]
            assert np.array_equal(block['raw'],c)
            # Cross-check the two independently recorded failure-weight sums by task.
            np.testing.assert_allclose(np.array(block['target'])[:,1:].sum(1),weights[-n:].sum(0),
                                       rtol=1.e-7,atol=1.e-5)
            out[k]['target']=rate(block['target'])
    if laws is not None:
        cohort=laws['last100_complete_starts']
        out['last100_complete_starts']={key:rate(cohort[key]) for key in ('raw','target')}
        assert (np.array(cohort['raw'])<=laws['last100_closed']['raw']).all()
        for k,q in laws.items():
            w=np.array(q['target'])
            n=np.array(q['raw'])
            sq=np.array(q['squares'])
            assert np.isfinite(sq).all() and (sq>=0.).all() and (w*w<=n*sq+1.e-6).all()
            assert (w<=2*n).all() and (sq<=2*w).all()
            out[k]['ess']=float(w.sum()**2/sq.sum())
    else:
        assert np.array_equal(weights,raw[:,:,1]-raw[:,:,2])
    return out


def tests(row):
    c=np.array([row['by_task'],row['safety'],row['timeout']]).T
    assert (c.sum(1)==20480).all() and sum(c[:,0])==row['success']
    out=rate(c)
    assert abs(out['macro']-row['macro'])<1e-12
    return out


def gap(root):
    cfg={'eight_plain54':('develop17','ordinary','SearchOrdinaryS66U1000'),
         'eight_weaklong54':('develop17','weaklong','SearchWeaklongS66U1000'),
         'eight_bandlong54':('develop18','bandlong','SearchBandlongS66U1000'),
         'original_plain54':('officialFive','ordinary','SearchOrdinaryS66U1000'),
         'original_plain59':('refreshFive59000','plain59','ExtendOrdinaryS68U5000')}
    source=Path('trainLaw60.json')
    a=json.loads(source.read_bytes())
    assert a['order']==['clean','safety','timeout'] and a['cohort']==[28800,31650] and a['ticks']==32000
    assert tuple(a['reports'])==METHODS
    out={}
    for tag,(name,key,stem) in cfg.items():
        report=ROOT/(name+'.json')
        d=json.loads(report.read_bytes())
        verify(d)
        assert d['machine']==tag.split('_')[0] and d['manifest']==STAMP
        folder=root/'transport50'/'review' if tag.startswith('eight') else Path('.')
        p=folder/(stem+'.json')
        r=json.loads(p.read_bytes())
        assert d['training'][key]['log']==r['log']
        assert d['totals'][key]['sha']==r['model']['sha']==d['training'][key]['sha']
        assert r['arm']=='control' and r['entropy']==0. and r['stem']==stem
        raw,weights=windows(p.with_suffix('.log'),r)
        law=a['reports'].get(key)
        if law:
            assert law['training']==digest(p)==d['training'][key]['training']
            assert law['model']==r['model']['sha']
        out[tag]=dict(training=digest(p),model=r['model']['sha'],evaluation=digest(report),
                      train=match(raw,weights,law['windows'] if law else None),test=tests(d['totals'][key]))
    return dict(source=digest(source),results=out)


def old(root):
    """Original reward, same 8741 evaluation. Reset at 54k and entropy are confounded."""
    control=None
    results={}
    for arm in ('control','tree'):
        for on in (True,False):
            name=arm+('_continuous_bonus' if on else '_restart_zero')
            history=[]
            for j in range(1,7):
                epoch=53000+j*1000
                if on:
                    stem,p,meta=info(arm,j)
                else:
                    method='ordinary' if arm=='control' else 'mean'
                    trial=Trial(method,66,1000) if j==1 else Trial(method,68,5000,1000)
                    stem=f'{trial.stem}-{epoch}'
                    log=Path(trial.stem+'.log')
                    record=json.loads(log.with_suffix('.json').read_bytes())
                    assert record['log']==digest(log) and record['entropy']==0.
                    p=verified(log,epoch,offset=trial.offset)
                    meta=checkpoint(p,j*1000,0.)
                    row,=[q for q in record['trace'] if q['updates']==j*1000]
                    assert meta['sha']==row['sha']
                d,ys,ids=audit(root/'validation8741',8741,{name:(stem,p)})
                q=d.pop('models')[name]
                assert q['sha']==meta['sha'] and ys[name].sum()==q['success']
                if control is None:
                    control=d,ids
                assert control[0]==d and np.array_equal(control[1],ids)
                entry=dict(at=epoch,model=q['sha'],record=q['record'],by100=sum(q['completed_by']['100']),
                           clean=q['success'],safety=sum(q['safety']),timeout=sum(q['timeout']))
                assert entry['clean']+entry['safety']+entry['timeout']==20480
                history.append(entry)
            results[name]=history
    return dict(bank=control[0]['bank'],trials=20480,arms=results)


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    print(json.dumps(dict(manifest=STAMP,tasks=list(TASKS),order=['clean','safety','timeout'],
                          gap=gap(root),historical=old(root)),allow_nan=False,indent=2))
