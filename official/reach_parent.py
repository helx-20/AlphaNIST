"""Recover one pre-cooldown training branch without selecting on evaluation outcomes."""
import json
from pathlib import Path
import re
import sys

METHODS=('growplain','growtree','flatplain')
REFERENCE='242054cd0010fae58c48d80e89ff604fa877b1950a543c9a50cad11d20882d1a'
BANK='7b956cb0825e03b34334a2fb22e755da6a4b03bc908b2db01a630fb32d00f1b4'
UNIFORM='1ccc484f4963d579cd253277fb77e59354d5b358b825fa86f93a28f82120624e'
FLAT_RATIO='b628624eed2bdb37f3b2046ae9031d0f23df329329e0103e4e9b1d17f7f54755'
RISK_CODE='634aa3e23c6847ffd86af435f74481d8f0fc14e2'
EVEN_CODE='ad9a031bfe3bdecb32bbed076b3de21d63e95f2c'
PILOT=36
UPDATES=5000
OPEN_UPDATES=4000


def duration(m,k):
    """k is the start of the new leg, in thousands. Only the risk legs change at 72k."""
    assert m in METHODS and type(k) is int and k>=68 and k%4==0
    return OPEN_UPDATES if m!='flatplain' and k>=72 else UPDATES


def preceding(m,k):
    return UPDATES if k==68 else duration(m,k-4)


def phase(k):
    """The new seed pair addresses a new segment of the same path, never a replica."""
    assert type(k) is int and k>=68 and k%4==0
    age=1000*k
    first=72+(k-68)//2
    return dict(age=age,first=first,steps=20*(age+1),count=8388739072+(age-53000)*262144,
                offset=(age-54000)*32)


def validate(e):
    m=e['source']
    cfg=phase(e['age']//1000)
    first=cfg['first']-2
    assert e['age']==cfg['age'] and m in METHODS
    assert e['job']==f'Search{m.capitalize()}S{first}U{preceding(m,e["age"]//1000)}' and e['seeds']==[first,first+1]
    assert e['bank']==BANK and (e['entropy_on'],e['entropy_off'])==(4000,0)
    assert e['steps']==cfg['steps'] and e['count']==cfg['count']
    assert len(e['records'])==len(set(e['records']))==2 and 9.9999997e-6<=e['lr']<=.010001
    assert re.fullmatch('[0-9a-f]{40}',e['code'])
    if e['age']==68000:
        assert e['code']==(EVEN_CODE if m=='flatplain' else RISK_CODE)
    fields=('actor','table','ratio','prefix','audit','pilot','previous')
    if m=='flatplain':
        assert e['table']==UNIFORM and e['ratio']==FLAT_RATIO
        assert not {'risk','model','scores','at'}&set(e)
    else:
        assert e['table']!=UNIFORM and e['ratio']!=FLAT_RATIO and e['at']==128000
        fields+=('risk','model','scores')
    for h in [*e['records'],*(e[k] for k in fields)]:
        assert re.fullmatch('[0-9a-f]{64}',h)
    assert e['actor']!=e['previous']
    return cfg


def read(root,m,k):
    """Run inside the previous segment's pinned verifier and training directory."""
    import torch
    from light_report import checkpoint
    from pool_catalog import check,score_table
    from refresh_fit import signature
    from state_risk import digest,load
    from target_training import fingerprint
    a=phase(k)
    age=a['age']
    flat=m=='flatplain'
    assert m in METHODS
    old=age-4000
    if flat:
        from wider_state import ident,trace,cut,verified,TRAIN,SEEDS
        tag,n=ident(age)
        trial=ident(old+PILOT)[0]
        arm='control'
    else:
        from more_state import ident,trace,cut,verified,TRAIN,SEEDS
        tag,n,arm=ident(m,age)
        trial=ident(m,old+PILOT)[0]
    assert n==preceding(m,k) and tuple(SEEDS)==(a['first']-2,a['first']-1)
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
    z=trace(prefix,age,smoke) if flat else trace(prefix,m,age,smoke)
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
           prefix=z['prefix' if flat else 'log'],entropy_on=z['entropy_on'],entropy_off=z['entropy_off'],
           pilot=digest(pilot),seeds=list(SEEDS),records=[])
    if flat:
        p,q=score_table(bank['cells'],torch.ones(262144,dtype=torch.float64))
        assert z['table']==UNIFORM and z['ratio']==FLAT_RATIO
    else:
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
        assert d['after']==([] if flat else [64000,128000])
        assert d['versions'].shape==(len(d['after'])+1,262144)
        assert torch.equal(raw['p'],p) and torch.equal(d['versions'][-1],q)
        if n==OPEN_UPDATES:
            assert d['reset_offset'][-1]==d['total']==r['total_draws']
            assert torch.count_nonzero(d['per_version'][-1])==0
            assert d['tick']==128000 and raw['ticks']==128000
        assert torch.equal((raw['p']/d['versions'][-1]).float(),ratio)
        e['records'].append(r['record'])
        del d,raw
    validate(e)
    return e


if __name__=='__main__':
    import torch
    torch.set_num_threads(4)
    print(json.dumps(read(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])),indent=2,allow_nan=False))
