"""Recover one 76k fixed-table continuation from the two complete draw histories."""
import json
from pathlib import Path
import re
import sys

from reach_parent import phase,BANK,REFERENCE

from fixed_draw import ORIGIN,TAGS,CAP,FLOOR,FIT,PINS


def stem(tag,n):
    assert tag in TAGS and n in (36,4000)
    return f'Renew{tag.capitalize()}S74U{n}'


def validate(e):
    v=phase(76)
    assert e['tag'] in TAGS and e['selected'] in PINS
    assert e['source']=='growtree' and e['job']==stem(e['tag'],4000) and e['age']==v['age']
    assert e['seeds']==[74,75] and e['bank']==BANK and e['at']==128000
    assert re.fullmatch('[0-9a-f]{40}',e['code']) and e['previous']==ORIGIN and e['actor']!=ORIGIN
    assert e['entropy_on']==4000 and e['entropy_off']==0
    assert e['steps']==v['steps'] and e['count']==v['count']
    assert len(e['records'])==len(set(e['records']))==2 and 9.9999997e-6<=e['lr']<=.010001
    assert e['limit']==CAP and e['age_floor']==FLOOR and e['fit']==FIT
    assert all(e[k]==PINS[e['selected']][k] for k in ('table','ratio','array','law'))
    assert (e['copies']==0 if e['tag']==TAGS[0] else e['copies']>0)
    assert e['records'][0]!=e['records'][1]
    keys=('gate','fit','actor','risk','table','ratio','prefix','audit','pilot','model','scores')
    for h in [*e['records'],*(e[k] for k in keys)]:
        assert re.fullmatch('[0-9a-f]{64}',h)
    return v


def recover(root):
    import torch
    from light_report import checkpoint
    from more_state import trace,verified,cut,TRAIN as code
    from pool_catalog import check,score_table
    from refresh_fit import signature
    from state_risk import digest,load
    from target_training import fingerprint
    from renew_rank import FIT as deployed,CENTER
    from more_plan import GATE,FIXED
    from renew_plan import TAG as tag, RULE, LIMIT
    import renew_plan
    file=Path(renew_plan.__file__).with_name('fixed.json')
    TAG,SMOKE=stem(tag,4000),stem(tag,36)
    assert digest(file)==GATE
    cfg=json.loads(file.read_bytes())
    assert cfg['train'] and cfg['split_limit']==LIMIT==CAP and cfg['fit']==deployed==FIT
    assert tag in TAGS and RULE=='price' and cfg['age_floor']==FLOOR
    pilot=Path(SMOKE+'.json')
    audit=Path(TAG+'.json')
    smoke=json.loads(pilot.read_bytes())
    report=json.loads(audit.read_bytes())
    log=audit.with_suffix('.log')
    for name,r,n in [(TAG,report,4000),(SMOKE,smoke,36)]:
        assert r['stem']==name and r['log']==digest(Path(name+'.log'))
        assert Path(name+'.out').read_text().splitlines()[-1]=='DONE'
        assert r['updates']==r['entropy_on']==n and r['entropy_off']==r['solver_faults']==0
        assert (r['code'],r['bank'],r['method'],r['arm'])==(code,BANK,'growtree','tree')
        assert (r['rule'],r['fit'],r['center'],r['limit'])==('price',FIT,CENTER,LIMIT)
        assert r['parent']==r['start']==ORIGIN and r['fixed_gate']==GATE
        assert r['fixed_tag']==tag and r['fixed_law']==FIXED['law'] and r['limit']==CAP
        assert all(x['tv']==0. for x in r['refresh']) and len(r['buffers'])==4
        assert all((x['branches']['copies']==0)==(tag==TAGS[0]) for x in r['ranks'])
    z=trace(cut(log.read_bytes(),76000),'growtree',76000,smoke)
    assert report['first']==z['first'] and z['solver_faults']==0 and z['ticks']==128000
    assert z['age']==76000 and z['parent']==ORIGIN and report['prefix']==z['log']
    path=verified(log,76000)
    info=checkpoint(path,23000,.006)
    assert info['sha']==report['model']['sha']==digest(path)
    opt=load(path)['optimizer_state_dict']
    assert [g['lr'] for g in opt['param_groups']]==[z['lr']]==[report['lr']]
    assert all(torch.isfinite(t).all() for row in opt['state'].values() for t in row.values() if torch.is_tensor(t))
    base=root/'target20'/'search'/TAG
    bank=check(root,BANK)
    risk=base/'risk-128000.pt'
    state=load(risk)
    fit=state['summary']
    assert [r['at'] for r in z['changes']]==[64000,128000]
    assert len(report['refresh'])==2 and fit==report['refresh'][-1]['fit']
    h=z['changes'][-1]
    assert digest(risk)==h['sha']==report['refresh'][-1]['sha']
    assert fit['at']==128000 and fit['previous']==report['refresh'][0]['fit']['current']
    assert fit['reference']==REFERENCE and fit['seed']==454731+phase(76)['offset']
    assert signature(state['model'])==fit['current']==h['network']
    assert fingerprint([state['scores']])==fit['scores']
    p,q=score_table(bank['cells'],state['scores'])
    ratio=(p/q).float()
    e=dict(source='growtree',job=TAG,age=76000,actor=info['sha'],previous=z['parent'],lr=z['lr'],
           bank=BANK,steps=info['optimizer_steps'],count=info['observations'],code=code,
           gate=GATE,fit=FIT,limit=LIMIT,age_floor=cfg['age_floor'],audit=digest(audit),
           tag=tag,selected=cfg['selected'],array=FIXED['array'],law=FIXED['law'],
           copies=sum(r['branches']['copies'] for r in report['ranks']),
           prefix=z['log'],entropy_on=z['entropy_on'],entropy_off=z['entropy_off'],pilot=digest(pilot),
           seeds=[74,75],records=[],at=fit['at'],risk=h['sha'],model=fit['current'],scores=fit['scores'],
           table=fingerprint([p,q]),ratio=fingerprint([ratio]))
    for seed,r in zip((74,75),report['ranks'],strict=True):
        path=base/f'tree-{seed}.pt'
        assert digest(path)==r['record'] and r['seed']==seed
        raw=load(path)
        assert raw['seed']==seed and raw['bank']==BANK and raw['mode']=='tree'
        d=raw['draw_summary']
        assert d['after']==[64000,128000] and d['versions'].shape==(3,262144)
        assert torch.equal(raw['p'],p) and all(torch.equal(v,q) for v in d['versions'])
        assert d['reset_offset'][-1]==d['total']==r['total_draws']
        assert torch.count_nonzero(d['per_version'][-1])==0 and d['tick']==raw['ticks']==128000
        assert torch.equal((raw['p']/d['versions'][-1]).float(),ratio)
        e['records'].append(r['record'])
        del d,raw
    validate(e)
    return e


if __name__=='__main__':
    import torch
    torch.set_num_threads(4)
    print(json.dumps(recover(Path(sys.argv[1])),indent=2,allow_nan=False))
