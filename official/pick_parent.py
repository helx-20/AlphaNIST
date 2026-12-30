"""Verify the last inverse selection or uniform training and the exact restart law."""
from hashlib import sha256
from pathlib import Path
import json,re,sys

ARMS={'mixed':'Mixed','wpick':'Wpick'}
ENTRY={'mixed':'eb33ac5ef99bd01fc821cacf2dedf345d587dec9','wpick':'c55bdbd4bf7082b39a08d4097ad66e830f52e1bb'}
REFERENCE='242054cd0010fae58c48d80e89ff604fa877b1950a543c9a50cad11d20882d1a'
BANK='7b956cb0825e03b34334a2fb22e755da6a4b03bc908b2db01a630fb32d00f1b4'
START='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
ORIGIN='9f50388a4af6797b032736a2b7630a252c7f4477cde94b34b67211c554332f7b'
PILOT=36
OPEN_UPDATES=2000


def phase(k):
    assert type(k) is int and k in (86,88,90)
    a=1000*k
    return dict(age=a,steps=(a+1)*20,count=16515203072+(a-84000)*262144,
                first=k-4,offset=a-84000)


def validate(x):
    t=x['dataset']
    assert t in ARMS
    assert type(x['age']) is int
    k=x['age']//1000
    a=phase(k)
    s=a['first']-2
    assert x['source']=='growplain' and x['age']==a['age'] and x['seeds']==[s,s+1]
    assert x['job']==f'{ARMS[t]}GrowplainS{s}U2000'
    assert x['steps']==a['steps'] and x['count']==a['count']
    assert x['at']==256000 and x['entropy_on']==2000 and x['entropy_off']==0
    assert x['bank']==BANK and x['actor']!=x['previous']
    assert x['selected']==524288000 and x['physical']==2097152000
    assert len(set(x['records']))==len(x['records'])==2
    assert 9.9999997e-6<=x['lr']<=.010001
    assert re.fullmatch('[0-9a-f]{40}',x['code'])
    for h in (*x['records'],*(x[k] for k in ('actor','prefix','pilot','audit','model','table','risk',
                                            'ratio','scores','previous','upstream'))):
        assert re.fullmatch('[0-9a-f]{64}',h)
    if k==86:
        assert x['upstream']==ORIGIN and x['code']==ENTRY[t] and x['previous']==START
    return a


def connect(x,prior):
    a=validate(x)
    assert sha256(prior).hexdigest()==x['upstream']
    p=json.loads(prior)
    assert x['previous']==p['actor'] and p['bank']==BANK and x['age']==p['age']+2000
    if x['age']>=88000:
        validate(p)
        assert p['dataset']==x['dataset']
    return a


def read(root,parent,k):
    import torch,more_plan
    from light_report import checkpoint
    from pool_catalog import check,score_table
    from refresh_fit import signature
    from state_risk import digest,load
    from target_training import fingerprint
    if parent=='wpick':
        from wpick_state import ident,trace,cut,verified,TRAIN,SEEDS
    else:
        from packet_state import ident,trace,cut,verified,TRAIN,SEEDS
    a=phase(k)
    age=a['age']
    upstream=Path(more_plan.__file__).with_name('reach.json').read_bytes()
    tag,n,arm=ident(parent,age)
    trial=ident(parent,age-2000+PILOT)[0]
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
    z=trace(prefix,parent,age,smoke)
    assert z['parent']==report['start'] and z['method']==parent and z['age']==age
    assert z['ticks']==256000 and z['entropy_on']==2000 and z['entropy_off']==0
    assert z['log']==report['prefix']
    assert report['first']==z['first'] and z['solver_faults']==0
    actor=verified(log,age)
    info=checkpoint(actor,age-53000,.006)
    opt=load(actor)['optimizer_state_dict']
    assert [g['lr'] for g in opt['param_groups']]==[z['lr']]
    assert all(torch.isfinite(t).all() for v in opt['state'].values() for t in v.values() if torch.is_tensor(t))
    base=root/'target20'/'search'/tag
    bank=check(root,BANK)
    e=dict(source='growplain',job=tag,age=age,actor=info['sha'],previous=z['parent'],lr=z['lr'],bank=BANK,
           steps=info['optimizer_steps'],count=info['observations'],code=TRAIN,audit=digest(audit),
           prefix=z['log'],entropy_on=z['entropy_on'],entropy_off=z['entropy_off'],
           pilot=digest(pilot),seeds=list(SEEDS),records=[],physical=report['total']['steps'],
           selected=report['total']['selected'])
    risk=base/'risk-256000.pt'
    state=load(risk)
    fit=state['summary']
    assert [r['at'] for r in z['changes']]==[256000]
    assert len(report['refresh'])==1 and fit==report['refresh'][-1]['fit']
    h=z['changes'][-1]
    assert digest(risk)==h['sha']==report['refresh'][-1]['sha']
    assert fit['at']==256000 and fit['previous']==more_plan.RECEIPT['model']
    assert fit['reference']==REFERENCE and fit['seed']==454731+960000+256000
    assert signature(state['model'])==fit['current']==h['network']
    assert fingerprint([state['scores']])==fit['scores']
    p,q=score_table(bank['cells'],state['scores'])
    e.update(at=fit['at'],risk=h['sha'],model=fit['current'],scores=fit['scores'])
    ratio=(p/q).float()
    e.update(table=fingerprint([p,q]),ratio=fingerprint([ratio]))
    for seed,r in zip(SEEDS,report['ranks'],strict=True):
        path=base/f'{arm}-{seed}.pt'
        sig=digest(path)
        assert sig==r['hashes'][path.name] and r['seed']==seed
        raw=load(path)
        assert raw['seed']==seed and raw['bank']==BANK and raw['mode']==arm
        d=raw['draw_summary']
        assert d['after']==[256000] and d['versions'].shape==(2,262144)
        assert torch.equal(raw['p'],p) and torch.equal(d['versions'][-1],q)
        assert torch.equal((raw['p']/d['versions'][-1]).float(),ratio)
        assert d['reset_offset'][-1]==d['total'] and d['tick']==raw['ticks']==256000
        assert torch.count_nonzero(d['per_version'][-1])==0
        e['records'].append(sig)
        del d,raw
    e.update(dataset=parent,upstream=sha256(upstream).hexdigest())
    assert info==report['model'] and z['lr']==report['lr'] and arm=='control'
    for d in (smoke,report):
        ref=d['reference']
        assert d['start']==e['previous'] and d['initial_lr']==more_plan.RECEIPT['lr']
        assert all(ref[j]==more_plan.RECEIPT[j] for j in ('risk','table','ratio'))
    connect(e,upstream)
    return e


if __name__=='__main__':
    import torch
    torch.set_num_threads(4)
    print(json.dumps(read(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])),indent=2,allow_nan=False))
