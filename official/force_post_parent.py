"""Continue C or CR with its own verified 88k policy and risk table. Run under its original sealed training modules."""
import sys,json,re
from pathlib import Path

REFERENCE='242054cd0010fae58c48d80e89ff604fa877b1950a543c9a50cad11d20882d1a'
BANK='7b956cb0825e03b34334a2fb22e755da6a4b03bc908b2db01a630fb32d00f1b4'
INITIAL='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
PILOT=36
OPEN_UPDATES=4000
CODE='22c203a8b4419067579b21d9468cd29c57e8d7c2'
DATA='07ade6267827f80fd615aac5395c9c9f5976374a311e66a8141304009806be1f'
ARMS={'forcefresh':('forcebag',False),'forcestay':('forceback',True)}


def validate(e):
    parent=e['dataset']
    assert parent in ('forcebag','forceback') and e['code']==CODE
    assert all(re.fullmatch('[0-9a-f]{64}',e[k]) for k in ('actor','audit','pilot'))
    assert e['age']==88000 and e['source']=='growplain' and e['seeds']==[80,81]
    assert e['job']==f'{parent.capitalize()}GrowplainS80U4000'
    assert (e['steps'],e['count'],e['at'])==(1760020,17563779072,128000)
    assert e['bank']==BANK and e['previous']==INITIAL and 9.9999997e-6<=e['lr']<=.010001
    assert (e['entropy_on'],e['entropy_off'])==(4000,0) and len(e['records'])==len(set(e['records']))==2
    for h in (*e['records'],*(e[k] for k in ('prefix','risk','model','scores','table','ratio'))):
        assert re.fullmatch('[0-9a-f]{64}',h)
    return dict(age=88000,first=82,steps=1760020,count=17563779072,offset=1088000)


def read(root,parent):
    import torch
    from light_report import checkpoint
    from pool_catalog import check
    from dense_bag import score_table,read_bag
    from refresh_fit import signature
    from state_risk import digest,load
    from target_training import fingerprint
    from more_state import ident,trace,cut,verified,TRAIN,SEEDS
    assert parent in ('forcebag','forceback') and read_bag()[0]['tag']=='forcebag'
    m='growplain'
    age=88000
    tag,n,arm=ident(m,age)
    trial=ident(m,84000+PILOT)[0]
    assert n==OPEN_UPDATES and tuple(SEEDS)==(80,81) and TRAIN==CODE
    audit=Path(tag+'.json')
    log=Path(tag+'.log')
    report=json.loads(audit.read_bytes())
    assert (report['code'],report['stem'],report['arm'],report['bank'])==(TRAIN,tag,arm,BANK)
    assert report['updates']==n and report['solver_faults']==0 and report['log']==digest(log)
    pilot=Path(trial+'.json')
    smoke=json.loads(pilot.read_bytes())
    assert smoke['stem']==trial and smoke['updates']==36 and smoke['code']==TRAIN
    assert smoke['log']==digest(pilot.with_suffix('.log'))
    for doc in (smoke,report):
        ref=doc['reference']
        assert ref['dataset']=='forcebag' and ref['copies']==DATA
        assert ref.get('recovery')==('forceback' if parent=='forceback' else None)
        assert doc['parent']==INITIAL and doc['solver_faults']==0
    assert smoke['initial']==report['initial']
    for a,b in zip(smoke['actions'],report['actions'],strict=True):
        assert a['seed']==b['seed']
        assert all(a[k][0]==b[k][0] for k in ('before','after','actions'))
    prefix=cut(log.read_bytes(),age)
    z=trace(prefix,m,age,smoke)
    assert z['parent']==report['start'] and z['method']==m and z['age']==age
    assert z['ticks']==128000 and z['entropy_on']==4000 and z['entropy_off']==0
    assert report['first']==z['first'] and z['solver_faults']==0
    actor=verified(log,age)
    info=checkpoint(actor,age-53000,.006)
    opt=load(actor)['optimizer_state_dict']
    assert [g['lr'] for g in opt['param_groups']]==[z['lr']]
    assert all(torch.isfinite(t).all() for v in opt['state'].values() for t in v.values() if torch.is_tensor(t))
    base=root/'target20'/'search'/tag
    bank=check(root,BANK)
    e=dict(source=m,job=tag,age=age,actor=info['sha'],previous=z['parent'],lr=z['lr'],bank=BANK,
           steps=info['optimizer_steps'],count=info['observations'],code=TRAIN,audit=digest(audit),
           prefix=z['log'],entropy_on=z['entropy_on'],entropy_off=z['entropy_off'],
           pilot=digest(pilot),seeds=list(SEEDS),records=[])
    risk=base/'risk-128000.pt'
    state=load(risk)
    fit=state['summary']
    assert [r['at'] for r in z['changes']]==[64000,128000]
    assert len(report['refresh'])==2 and fit==report['refresh'][-1]['fit']
    h=z['changes'][-1]
    assert digest(risk)==h['sha']==report['refresh'][-1]['sha']
    assert fit['at']==128000 and fit['previous']==report['refresh'][0]['fit']['current']
    assert fit['reference']==REFERENCE and fit['seed']==454731+1088000
    assert signature(state['model'])==fit['current']==h['network']
    assert fingerprint([state['scores']])==fit['scores']
    p,q=score_table(bank['cells'],state['scores'])
    e.update(at=fit['at'],risk=h['sha'],model=fit['current'],scores=fit['scores'])
    ratio=(p/q).float()
    e.update(table=fingerprint([p,q]),ratio=fingerprint([ratio]))
    for seed,r in zip(SEEDS,report['ranks'],strict=True):
        path=base/f'{arm}-{seed}.pt'
        assert digest(path)==r['record'] and r['seed']==seed
        raw=load(path)
        assert raw['seed']==seed and raw['bank']==BANK and raw['mode']==arm
        d=raw['draw_summary']
        assert d['after']==[64000,128000]
        assert d['versions'].shape==(len(d['after'])+1,262144)
        assert torch.equal(raw['p'],p) and torch.equal(d['versions'][-1],q)
        if n==OPEN_UPDATES:
            assert d['reset_offset'][-1]==d['total']==r['total_draws']
            assert torch.count_nonzero(d['per_version'][-1])==0
            assert d['tick']==128000 and raw['ticks']==128000
        assert torch.equal((raw['p']/d['versions'][-1]).float(),ratio)
        e['records'].append(r['record'])
        del d,raw
    e["dataset"]=parent
    validate(e)
    return e


if __name__=='__main__':
    import torch
    torch.set_num_threads(4)
    print(json.dumps(read(Path(sys.argv[1]),sys.argv[2]),indent=2,allow_nan=False))
