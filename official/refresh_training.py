"""Align two risk refreshes to the closed training windows, before using test data."""
import json
import math
from pathlib import Path
import sys

import numpy as np

from light_training import pair
from parallel_report import signature
from state_risk import digest
from slowdown import series

UNITS=8192*32
NAMES={'plain':'ExtendOrdinaryS68U5000','fixed':'ExtendMeanS68U5000','fresh':'RefreshMeanS68U5000'}


def reconciled(update,training):
    """Count unique training starts separately from weighted descendant paths."""
    plan=update['summary']
    assert len(plan['sources'])==len(update['ppo'])==2
    counts={k:dict(paths=0,roots=0,safety=0,timeout=0) for k in ('train','held')}
    for i,(s,p,r) in enumerate(zip(plan['sources'],update['ppo'],training['ranks'],strict=True)):
        assert i==s['rank']==p['rank'] and p['seed']==r['seed'] and p['coverage']==r['coverage']
        for k,t in counts.items():
            v=s[k]
            assert sum(v['classes'])==v['paths'] and 0<v['roots']<=v['paths']
            t['paths']+=v['paths']
            t['roots']+=v['roots']
            t['safety']+=v['classes'][1]
            t['timeout']+=v['classes'][2]
        assert p['held']==s['held']['paths']
        assert p['checked']==s['train']['paths']+p['held']
        assert p['copies']==p['checked']-s['train']['roots']-s['held']['roots']
        assert p['safety']==s['train']['classes'][1]+s['held']['classes'][1]
        assert p['failures']==p['safety']+s['train']['classes'][2]+s['held']['classes'][2]
    for side in ('before','after'):
        q=plan[side]
        assert [r['task'] for r in q['tasks']]==list(range(5))
        hit,unsafe,mass=[sum(r[k] for r in q['tasks']) for k in ('hit','unsafe','mass')]
        assert math.isclose(q['coverage'],hit/unsafe,rel_tol=1.e-12)
        assert math.isclose(q['top_rate'],hit/mass,rel_tol=1.e-12)
    return counts


def rates(counters):
    fields=('steps','done','failed','safety','timeout')
    v={k:sum(c[k] for c in counters) for k in fields}
    assert v['steps']==len(counters)*UNITS*1000
    assert v['done']>v['failed']==v['safety']+v['timeout']
    return dict(**v,per_10k={k:10000.*v[k]/v['steps'] for k in ('failed','safety','timeout')},
                steps_per_episode=v['steps']/v['done'])


def blocks(t):
    rows=t['intervals']
    assert [x['end'] for x in rows]==list(range(2000,6001,1000))
    for r in rows:
        n,done,clean,safety,_=np.asarray(r['task_counts']).sum(0)
        assert n==r['steps']==UNITS*1000 and done==r['done']
        assert done-clean==r['failed'] and safety==r['safety']
    assert all(t['total'][k]==sum(r[k] for r in rows) for k in ('steps','done','failed','safety','timeout'))
    assert [r['updates'] for r in t['trace']]==list(range(1200,6001,200))
    z=[]
    for i,r in enumerate(rows):
        p=t['trace'][5*i:5*i+5]
        assert sum(x['actions'] for x in p)==UNITS*1000 and p[-1]['updates']==r['end']
        z.append(dict(end=r['end']+53000,model=p[-1]['sha'],**rates([r]),
                      any_root_ess=r['coefficients']['any']['root_ess'],
                      copies=sum(x['prefix_copies'] for x in p),
                      over_cap=sum(x['over_cap'] for x in p)/r['steps'],
                      arm_std=p[-1]['arm'],grip_std=p[-1]['grip']))
    return dict(intervals=z,pre=rates(rows[:1]),first=rates(rows[1:3]),second=rates(rows[3:]),
                all=rates(rows),post=rates(rows[1:]))


def build():
    report=Path(NAMES['fresh']+'Audit.json')
    v=json.loads(report.read_bytes())
    out={}
    t={}
    for k,name in NAMES.items():
        path=Path(name+'.json')
        log=Path(name+'.log')
        x=json.loads(path.read_bytes())
        assert x['log']==digest(log) and x['stem']==name
        assert x['updates']==5000 and x['entropy']==x['solver_faults']==0
        assert [r['seed'] for r in x['ranks']]==[68,69]
        assert x['model']['optimizer_steps']==1180020 and x['total']['steps']==5000*UNITS
        assert x['trace'][-1]['sha']==x['model']['sha']
        assert sum(r['over_cap'] for r in x['trace'])==x['over_cap']
        out[k]=dict(stem=name,training=digest(path),start=x['start'],initial_lr=x['initial_lr'],
                    ranks=signature(x),log=x['log'],tensorboard=series(log),**blocks(x))
        t[k]=x
    assert t['fresh']==v['training'] and v['reference']==out['fixed']['training']
    for key in ('fixed','fresh'):
        pair(t['plain'],t[key],offset=1000)
    assert len({r['log'] for r in out.values()})==3
    for name in ('initial_lr','start','ranks'):
        assert out['fresh'][name]==out['fixed'][name]
    r=Path(NAMES['fresh']+'Replay2.json')
    audits=json.loads(r.read_bytes())
    assert len(audits)==len(v['refresh'])==2
    updates=[]
    for i,(z,e) in enumerate(zip(v['refresh'],audits,strict=True)):
        assert z['summary']==e['summary'] and z['sha']==e['sha']
        s=z['summary']
        assert s['at']==[32000,96000][i] and s['first']==s['at']-350-16000
        assert s['hold']==s['at']-350-1600 and s['stop']==s['at']-350
        assert s['previous']!=s['current']
        if i:
            assert v['refresh'][0]['summary']['current']==s['previous']
        updates.append(dict(at=54000+s['at']//32,samples=reconciled(z,t['fresh']),**{
            k:s[k] for k in ('before','after','previous','current','lr','batch','steps','threads')}))
    return dict(audit=digest(report),replay=digest(r),refresh=updates,training=out)


if __name__=='__main__':
    assert len(sys.argv)==1
    print(json.dumps(build(),indent=2,allow_nan=False))
