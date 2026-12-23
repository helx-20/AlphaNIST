"""Disentangle the live slot monitor, pooled training counts and fixed-bank tests."""
from ast import literal_eval
import json
from pathlib import Path
import re
import sys
import numpy as np

from adaptive_audit import rows
from adaptive_compare import get
from five_banks import locate,source
from fixed_five import STAMP,TASKS,SEEDS,verify
from state_risk import digest


BASE=Path('IsaacLab/source')
FILES={
    'tasks/utils/success_monitor.py':'b6b5109d50d27317f2c77f3a70633a8f39a220cc50491d4ba2841a32a661e8fe',
    'tasks/contrib/nist/utils/variant_event_combinators.py':'225e0ca293b9e806de14fdd80704fd903d63e26282851f6eb9a92aa4d8b22321',
    'tasks/contrib/nist/utils/variant_sampling.py':'258e43e98f0764b763b906d4f3f1088bfdc1e183194ace9662237d0fcefa1bd6',
    'lab/envs/reset/sampling_scores.py':'fa2c3bbb57245504c6ff8ecb845ff006049addecf39e3e0916ecda1fcbce9bfa',
    'logger.py':'20ab0c2e17b0297145504060122abda9419fb8b0913ec154e9bd1895f8f3e89b'}


def code():
    from rsl_rl.utils import logger
    for k,sha in FILES.items():
        if k=='logger.py':
            p=Path(logger.__file__)
        else:
            tree,name=k.split('/',1)
            lib='isaaclab_tasks' if tree=='tasks' else 'isaaclab'
            p=BASE/lib/lib/name
        assert digest(p)==sha
    return FILES


def display(lines,iteration):
    """The printed scalar belongs to the specified iteration, not the last line of the file."""
    positions=[(j,int(m.group(1))) for j,x in enumerate(lines)
               if (m:=re.search(r'Learning iteration (\d+)/\d+',x))]
    hits=[j for j,k in positions if k==iteration]
    assert len(hits)==1,iteration
    start=hits[0]
    stop=next((j for j,k in positions if j>start),len(lines))
    values=[float(x.split(':')[1]) for x in lines[start:stop] if x.strip().startswith('Metrics/success_rate:')]
    assert len(values)==1 and 0<=values[0]<=1,iteration
    return values[0]


def snapshot(data):
    assert len(data)==5 and sum(row[0] for row in data)==8192
    for n,seen,full,rate in data:
        assert 0<=full<=seen<=n and seen>0 and 0<=rate<=1
    seen=sum(row[1] for row in data)
    full=sum(row[2] for row in data)
    return dict(available=8192,measured=seen,full=full,mean=sum(v*k for _,k,_,v in data)/seen,by_task=data)


def prefix(lines,tag):
    values=[line[len(tag)+1:] for line in lines if line.startswith(tag+' ')]
    assert len(values)==1,tag
    return values[0]


def rj(lines,tick,combined,monitors):
    """Count rank-slot pairs once. Max successes and max completions need not have the same slot."""
    stats=[]
    coverage=[]
    for rank in range(2):
        raw=prefix(lines,f'RJ_LOCAL {rank} {tick}')
        detail,visits=literal_eval('['+raw.replace(']] [[',']], [[')+']')
        assert len(detail)==len(visits)==7
        assert sum(r[0] for r in visits)==monitors[rank]['by_task'][4][0]
        for a,(n,used,good,peak,best) in zip(detail,visits,strict=True):
            _,done,clean,unsafe,assembled=a
            assert 0<used<=n and 0<=good<=used
            assert 0<=clean<=assembled<=clean+unsafe<=done
            assert best<=peak<=done and peak*used>=done and best*good>=clean
        stats.append(detail)
        coverage.extend(visits)
    totals=np.sum(stats,axis=0)
    np.testing.assert_array_equal(totals,literal_eval(prefix(lines,f'RJ_WINDOW {tick}')))
    np.testing.assert_array_equal(totals.sum(0),combined[4])
    available,used,good=np.sum(coverage,axis=0)[:3]
    return dict(available=int(available),used=int(used),succeeded=int(good),
                max_completed=max(d[3] for d in coverage),complete=int(combined[4][1]),
                across_rank_tags=coverage)


def extract(lines,iteration,tick):
    assert iteration in (54000,55000,57000,59000)
    assert tick==(32000 if iteration==54000 else (iteration-54000)*32)
    monitors=[snapshot(literal_eval(prefix(lines,f'FIVE_LOCAL {j} {tick}'))) for j in range(2)]
    tab=np.asarray(literal_eval(prefix(lines,f'FIVE_WINDOW {tick}')))
    assert tab.shape==(5,5) and (tab>=0).all() and (tab==tab.astype(np.int64)).all()
    steps,n,ok,safety,asm=tab.T
    assert steps.sum()==8192*32*100 and (n>0).all()
    assert ((ok<=asm)&(asm<=ok+safety)&(ok+safety<=n)&(n<=steps)).all()
    def audit(t):
        raw=prefix(lines,f'AUDIT {t}').split(' lr ')[0]
        a=literal_eval(raw)
        assert a[0]==a[-1]==0 and len(a)==5
        return np.array(a)
    delta=audit(tick)-audit(tick-3200)
    assert delta[1]==n.sum() and delta[3]==asm.sum()
    return dict(iteration=iteration,tick=tick,display=display(lines,iteration),monitor=monitors,
                window=dict(updates=100,completed=int(n.sum()),clean=int(ok.sum()),assembled=int(asm.sum()),
                            safety=int(safety.sum()),timeout=int((n-ok-safety).sum()),
                            both=int((asm-ok).sum()),pooled=float(ok.sum()/n.sum()),
                            macro=float((ok/n).mean()),by_task=tab.astype(int).tolist()),
                rj45=rj(lines,tick,tab,monitors))


def checkpoint(name):
    if name in ('ordinary','official'):
        stem,k=source(name)
        model,sha,log=locate('original',name)
        report=Path('officialFive.json')
        tick=32000
    else:
        assert name in ('adaptive55','adaptive57','adaptive59')
        stem='AdaptiveS68U5000'
        k=int(name[-2:])*1000
        tick=(k-54000)*32
        model,sha,log=get(k)
        report=Path(f'adaptiveFive{k}.json')
    path=Path(stem+'.log')
    assert log==digest(path)
    cfg=model.parent/'params'/'env.yaml'
    text=cfg.read_text()
    for s in ('monitored_history_len: 50','target: 0.66','kappa: 1.0','beta_weight: 1.0','floor: 0.0001',
              'uniform_weight: 0.0','variant_sampling:BalancedVariantScore','monitor_exclude_terms:\n      - solver_fault'):
        assert s in text
    d=json.loads(report.read_bytes())
    verify(d)
    info=d['totals'][name]
    assert sha==info['sha']
    lines=path.read_text().splitlines()
    assert not rows(lines,'SOLVER_FAULT')
    assert sorted(rows(lines,'SAMPLER'))==[f'{i} BalancedVariantScore 5 7' for i in (
           (66,67) if k==54000 else (68,69))]
    assert bool(rows(lines,'TARGET_START'))==(name=='ordinary')
    row=extract(lines,k,tick)
    row.update(model=sha,training_log=log,environment=digest(cfg),test_report=digest(report),
               test_success=info['success'],test_macro=info['macro'])
    return row


def run(mode):
    keys=['ordinary','official']
    if mode=='series':
        keys.extend(['adaptive55','adaptive57','adaptive59'])
    else:
        assert mode=='initial'
    return dict(code=code(),manifest=STAMP,tasks=TASKS,banks=SEEDS,trials=102400,
                monitor_fields=['available','measured','full','mean'],
                window_fields=['steps','completed','clean','safety','assembled'],
                rj_fields=['available','used','succeeded','max_completed','max_clean'],
                points={k:checkpoint(k) for k in keys})


if __name__=='__main__':
    assert len(sys.argv)==2
    print(json.dumps(run(sys.argv[1]),indent=2,allow_nan=False))
