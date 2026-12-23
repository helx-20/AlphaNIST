"""Bind two 64k parents to the last refit *before* cooldown, without opening test results."""
import json
from pathlib import Path
import re
import sys

ORIGINS=('growplain','growtree')
CODES=('p','t')
TRIALS=tuple('finish'+s+k for s in CODES for k in 'abc')
BASE=64000
FIRST=152
SEEDS=(FIRST,FIRST+1)
PILOT=40
STEPS=1000
UNIFORM='1ccc484f4963d579cd253277fb77e59354d5b358b825fa86f93a28f82120624e'
FLAT_RATIO='b628624eed2bdb37f3b2046ae9031d0f23df329329e0103e4e9b1d17f7f54755'
GROW='dfe923a0da73d54034d6575b5e425b90ed851334'


def source(name):
    assert name in TRIALS
    return ORIGINS[CODES.index(name[-2])]


def spec(name,n):
    assert name in TRIALS and n in (PILOT,STEPS)
    return f'Search{name.capitalize()}S{FIRST}U{n}',('tree' if name.endswith('c') else 'control')


def expand(doc):
    assert set(doc)==set(ORIGINS)
    for m in ORIGINS:
        e=doc[m]
        assert e['source']==m and e['job']==f'Search{m.capitalize()}S68U7000'
        assert (e['age'],e['at'],e['code'])==(BASE,192000,GROW) and 9.9999997e-6<=e['lr']<=.010001
        assert e['table']!=UNIFORM and e['ratio']!=FLAT_RATIO
        assert len(e['records'])==2 and e['records'][0]!=e['records'][1]
        for v in [*e['records'],*[e[k] for k in ('actor','risk','model','scores','table','ratio','audit','prefix')]]:
            assert re.fullmatch('[0-9a-f]{64}',v)
    for k in ('actor','model','table','ratio','scores','audit','risk','prefix'):
        assert doc['growplain'][k]!=doc['growtree'][k]
    out={}
    for name in TRIALS:
        e=dict(doc[source(name)])
        e.update(donor_table=e['table'],donor_ratio=e['ratio'],mode=spec(name,STEPS)[1],
                 uniform=name.endswith('a'))
        if e['uniform']:
            e.update(table=UNIFORM,ratio=FLAT_RATIO)
        out[name]=e
    return out


def read_one(root,m):
    import torch
    from grow_state import cut,trace,verified,ident,BANK,REFERENCE,TRAIN
    from grow_source import PARENTS
    from light_report import checkpoint
    from pool_catalog import check,score_table
    from refresh_fit import signature
    from state_risk import digest,load
    from target_training import fingerprint
    assert m in ORIGINS and TRAIN==GROW
    tag,n,arm=ident(m,BASE)
    audit=Path(tag+'.json')
    data=json.loads(audit.read_bytes())
    assert (data['code'],data['stem'],data['bank'],data['arm'])==(GROW,tag,BANK,arm)
    assert data['updates']==n==7000 and data['start']==PARENTS[m]['actor'] and not data['solver_faults']
    log=audit.with_suffix('.log')
    assert digest(log)==data['log']
    pilot=Path(ident(m,58060)[0]+'.json')
    pr=json.loads(pilot.read_bytes())
    assert digest(pilot.with_suffix('.log'))==pr['log']
    hist=trace(cut(log.read_bytes(),BASE),m,BASE,pr)
    assert hist['entropy_on']==6000 and hist['entropy_off']==0 and len(hist['changes'])==3
    actor=verified(log,BASE)
    report=checkpoint(actor,BASE-53000,.006)
    assert report['optimizer_steps']==1280020 and report['observations']==11272323072
    opt=load(actor)['optimizer_state_dict']
    assert [g['lr'] for g in opt['param_groups']]==[hist['lr']]
    assert all(torch.isfinite(v).all() for r in opt['state'].values() for v in r.values() if torch.is_tensor(v))
    rootdir=root/'target20'/'search'/tag
    path=rootdir/'risk-192000.pt'
    z=load(path)
    fit=z['summary']
    change=hist['changes'][-1]
    assert digest(path)==change['sha']==data['refresh'][2]['sha']
    assert len(data['refresh'])==3 and fit==data['refresh'][2]['fit']
    assert fit['at']==change['at']==192000 and fit['reference']==REFERENCE
    assert fit['previous']==data['refresh'][1]['fit']['current']
    assert signature(z['model'])==fit['current']==change['network']
    assert fingerprint([z['scores']])==fit['scores']
    bank=check(root,BANK)
    p,q=score_table(bank['cells'],z['scores'])
    ratio=(p/q).float()
    records=[]
    for seed,row in zip((68,69),data['ranks'],strict=True):
        f=rootdir/f'{arm}-{seed}.pt'
        assert digest(f)==row['record'] and row['seed']==seed
        raw=load(f)
        assert raw['mode']==arm and raw['bank']==BANK and raw['seed']==seed
        draws=raw['draw_summary']
        assert draws['after']==[64000,128000,192000] and draws['versions'].shape==(4,len(p))
        assert torch.equal(raw['p'],p) and torch.equal(draws['versions'][-1],q)
        assert torch.equal((raw['p']/draws['versions'][-1]).float(),ratio)
        records.append(row['record'])
        del raw,draws
    return dict(source=m,job=tag,code=GROW,age=BASE,actor=report['sha'],lr=hist['lr'],audit=digest(audit),
                prefix=hist['log'],at=fit['at'],risk=change['sha'],model=fit['current'],scores=fit['scores'],
                table=fingerprint([p,q]),ratio=fingerprint([ratio]),records=records)


def collect(root):
    import torch
    torch.set_num_threads(4)
    result={m:read_one(root,m) for m in ORIGINS}
    expand(result)
    return result


if __name__=='__main__':
    print(json.dumps(collect(Path(sys.argv[1])),indent=2,allow_nan=False))
