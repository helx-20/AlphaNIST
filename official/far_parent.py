"""Bind each continuation to its own policy, sampling law, optimizer and last risk estimate."""
import sys,json,re
from pathlib import Path
from hashlib import sha256

REFERENCE='242054cd0010fae58c48d80e89ff604fa877b1950a543c9a50cad11d20882d1a'
BANK='7b956cb0825e03b34334a2fb22e755da6a4b03bc908b2db01a630fb32d00f1b4'
COPIES='07ade6267827f80fd615aac5395c9c9f5976374a311e66a8141304009806be1f'
PILOT=36
OPEN_UPDATES=4000
ARMS={k:k.capitalize() for k in ('forcefresh','forcestay')}
BASE={'forcefresh':'cc8f823b042c6ddcade80f16902a7ffa2c7503fd','forcestay':'76fac4b55e8d63ac3568a3f998466543d83790ab'}
ORIGIN={'forcefresh':'bb899b74b372d32db17b94b96cd5d23dc9cc90347c60a9ec13e007e339c51c5d',
        'forcestay':'6d9d2d2af96f7ffa57e93b818190e0484e10b4c07cddb5081ac11f2eac40e3f6'}


def phase(k):
    assert type(k) is int and k in (92,96)
    age=k*1000
    return dict(age=age,first=84+(k-92)//2,steps=20*(age+1),
                count=8388739072+(age-53000)*262144,offset=(age-54000)*32)


def law(parent):
    assert parent in ARMS
    return dict(copies=COPIES,recovery=parent=='forcestay',clock=parent)


def validate(e):
    parent=e['dataset']
    k=e['age']//1000
    cfg=phase(k)
    first=cfg['first']-2
    assert e['age']==cfg['age'] and e['source']=='growplain' and e['seeds']==[first,first+1]
    assert e['job']==f'{ARMS[parent]}GrowplainS{first}U4000' and e['law']==law(parent)
    assert (e['steps'],e['count'],e['at'])==(cfg['steps'],cfg['count'],128000)
    assert e['bank']==BANK and 9.9999997e-6<=e['lr']<=.010001
    assert (e['entropy_on'],e['entropy_off'])==(4000,0) and len(e['records'])==len(set(e['records']))==2
    for h in (*e['records'],*(e[j] for j in ('prefix','risk','model','scores','table','ratio','actor',
                                           'audit','pilot','upstream','previous'))):
        assert re.fullmatch('[0-9a-f]{64}',h)
    assert re.fullmatch('[0-9a-f]{40}',e['code']) and e['previous']!=e['actor']
    if k==92:
        assert e['code']==BASE[parent] and e['previous']==ORIGIN[parent]
    else:
        assert e['code'] not in BASE.values()
    return cfg


def connect(e,prior):
    cfg=validate(e)
    assert sha256(prior).hexdigest()==e['upstream']
    p=json.loads(prior)
    assert p['actor']==e['previous'] and p['age']==cfg['age']-4000 and p['bank']==BANK
    if e['age']>92000:
        validate(p)
        assert p['dataset']==e['dataset'] and p['law']==e['law']
    else:
        assert p['dataset']=={'forcefresh':'forcebag','forcestay':'forceback'}[e['dataset']]
        assert p['code']=='22c203a8b4419067579b21d9468cd29c57e8d7c2'
    return cfg


def read(root,parent,k):
    import torch
    import more_plan
    from light_report import checkpoint
    from pool_catalog import check
    from dense_bag import score_table,read_bag
    assert read_bag()[0]['tag']=='forcebag'
    from refresh_fit import signature
    from state_risk import digest,load
    from target_training import fingerprint
    from more_state import ident,trace,cut,verified,TRAIN,SEEDS
    a=phase(k)
    m='growplain'
    age=a['age']
    upstream=Path(more_plan.__file__).with_name('reach.json').read_bytes()
    tag,n,arm=ident(m,age)
    trial=ident(m,age-4000+PILOT)[0]
    assert n==OPEN_UPDATES and tuple(SEEDS)==(a['first']-2,a['first']-1)
    audit=Path(tag+'.json')
    log=Path(tag+'.log')
    report=json.loads(audit.read_bytes())
    assert (report['code'],report['stem'],report['arm'],report['bank'])==(TRAIN,tag,arm,BANK)
    assert report['updates']==n and report['solver_faults']==0 and report['log']==digest(log)
    pilot=Path(trial+'.json')
    smoke=json.loads(pilot.read_bytes())
    assert smoke['stem']==trial and smoke['updates']==36 and smoke['code']==TRAIN
    assert smoke['log']==digest(pilot.with_suffix('.log'))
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
    assert fit['reference']==REFERENCE and fit['seed']==454731+a['offset']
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
    e.update(dataset=parent,law=law(parent),upstream=sha256(upstream).hexdigest())
    assert info==report['model'] and z['lr']==report['lr'] and arm=='control'
    for d in (smoke,report):
        ref=d['reference']
        assert ref['dataset']=='forcebag' and ref.get('copies')==e['law']['copies']
        assert ref.get('recovery')==(parent if e['law']['recovery'] else None)
        assert d['start']==e['previous'] and d['initial_lr']==more_plan.RECEIPT['lr']
        assert all(ref[j]==more_plan.PARENTS[m][j] for j in ('risk','table','ratio'))
    connect(e,upstream)
    return e


if __name__=='__main__':
    import torch
    torch.set_num_threads(4)
    print(json.dumps(read(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])),indent=2,allow_nan=False))
