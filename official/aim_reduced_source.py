"""Use the four original controls, including the exact checkpoints and the exact five-bank trials."""
from pathlib import Path
import json,sys
import torch
import numpy as np
import probe_panel as prior
from aim_noise_source import (CARDS,SEEDS,AGES,HERE,native,LOCK,BASE,EVAL,STD,identical,
                              naming,inputs,network,behavior,validate,digest,load,BANKS)
from aim_teacher import record
from fixed_five import verify
from five_development import audit,summary,five_log
from replica_metric import check_slots
from global_suite import batch

PLAN='29bb1a641b884cdb1edef987be51c38607e9d5505a761689c3a22b3f956c3451'
PIN='2a2956f201afa5c169ec02490c97576364859d5db252a0332a0ef055f1942ba0'
CONTROL=Path('probeScale76.json')
BASES={74:('j76r74','b'),76:('z76r76','base'),78:('j76r78','c'),80:('z76r80','base')}
CELLS={f'c93j{a}':a for a in AGES}
assert tuple(BASES)==AGES and prior.dose.CARDS==CARDS and prior.dose.MULT==.6


def endpoint(root,key):
    a=CELLS[key]
    p=root/'aimReduced93'/key/f'model_{a}000.pt'
    assert p.resolve()==root.resolve()/'aimReduced93'/key/p.name
    return p


def metadata(a):
    assert a in AGES
    return Path(f'aimReduced93x{a}.json')


def old_panel():
    assert digest(HERE/CONTROL)==PIN==digest(CONTROL)
    old=json.loads(CONTROL.read_bytes())
    verify(old)
    assert old['multiplier']==.6 and old['devices']==CARDS
    assert old['files']==prior.FILES
    return old


def parent(root,a,old):
    key,stage=BASES[a]
    assert key==prior.KEY['plain',a]
    source,mark=prior.decode(key)
    meta=source.metadata(stage)
    data=prior.read(meta)
    assert data['stage']==stage and data['base']==EVAL and data['program']==digest(Path(source.__file__))
    assert data['seeds']==list(SEEDS) and data['n']==9600
    y=data['models'][key]
    path=source.endpoint(root,key)
    orig,receipt=native(root,'p',a)
    name=naming('p',a)[1]
    assert y['name']==name and receipt['sha']==y['source']
    assert y['key']==key and y['gpu']==CARDS and y['multiplier']==.6
    assert y['sha']==digest(path)==old['totals'][key]['sha']
    actor=load(orig)['actor_state_dict']
    model=load(path)
    expected=source.spec(key,actor,receipt['sha'])
    validate(model,expected)
    scale=model['actor_state_dict'][STD]
    assert identical(scale,actor[STD]*.6)
    assert all(identical(v,actor[k]) for k,v in model['actor_state_dict'].items() if k!=STD)
    sign=f"{mark} {key} evaluate.py {data['program']} {stage} 0.6"
    return path,y['sha'],digest(meta),sign,scale


def original(root,old):
    rows={BASES[a][0]:parent(root,a,old) for a in AGES}
    actors={n:(n,row[0]) for n,row in rows.items()}
    slots=[]
    records=[]
    for i,(s,h) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(s)
        assert digest(folder/'bank.pt')==h and SEEDS[i]==s
        rec,_,ids=audit(folder,s,actors)
        slots.append(ids)
        logs={}
        ref=old['records'][i]
        keys=None
        for n,(path,sha,token,sign,_) in rows.items():
            y=rec['models'][n]
            assert y['sha']==sha and y==ref['models'][n]
            logs[n]=five_log('original',n,s,y,path,token,folder)
            assert logs[n]['gpu']==CARDS[i] and logs[n]==ref['logs'][n]
            prior.confirm(Path(f'five-{n}-{s}.log').read_text().splitlines(),sign)
            _,keys=record(root,rec,n,keys)
        np.testing.assert_array_equal(batch([v['slots'] for v in keys]),ids)
        assert all(rec[t]==ref[t] for t in ('seed','bank','initial','slots'))
        records.append(dict(**rec,logs=logs))
    check_slots(np.stack(slots))
    assert summary(records,list(rows))=={key:old['totals'][key] for key in rows}
    return {key:dict(sha=sha,sigma=v.tolist(),trials=old['totals'][key]) for key,(_,sha,_,_,v) in rows.items()}


def spec(key,actor,sha,scale,donor):
    a=CELLS[key]
    assert scale.shape==actor[STD].shape==(8,) and scale.dtype==actor[STD].dtype
    assert torch.isfinite(scale).all() and (scale>0.).all() and not identical(scale,actor[STD])
    clone={k:(scale if k==STD else v).clone() for k,v in actor.items()}
    return dict(diagnostic=dict(key=key,name=naming('j',a)[1],source=sha,donor=BASES[a][0],
                                 donor_sha=donor,panel=PIN),actor_state_dict=clone)


def build(root,a,save):
    assert a in AGES
    assert digest(HERE/'evaluate.py')==EVAL and digest(HERE/'AIM_TRAIN_CN.md')==LOCK
    assert digest(HERE/'AIM_REDUCED_CN.md')==PLAN
    key=f'c93j{a}'
    _,donor,_,_,scale=parent(root,a,old_panel())
    orig,row=native(root,'j',a)
    raw=load(orig)['actor_state_dict']
    expected=spec(key,raw,row['sha'],scale,donor)
    p=endpoint(root,key)
    if save and not p.exists():
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb') as f:
            torch.save(expected,f)
    model=load(p)
    validate(model,expected)
    clone=model['actor_state_dict']
    assert identical(clone[STD],scale)
    torch.manual_seed(93261228)
    obs,sets,src=inputs(root,BASE)
    obs=obs[sets['uniform']]
    assert len(obs)==9600
    net=network(obs)
    with torch.inference_mode():
        old,mu=behavior(net,obs,raw)
        changed,other=behavior(net,obs,clone)
        assert identical(mu,other) and old['mean']==changed['mean']
    data=dict(**expected['diagnostic'],sha=digest(p),gpu=CARDS)
    probe=dict(native=old,changed=changed,sigma=raw[STD].tolist(),donated=scale.tolist())
    return dict(stage='x'+str(a),program=digest(Path(__file__)),base=EVAL,design=PLAN,
                models={key:data},n=len(obs),inputs=src,seeds=list(SEEDS),probe={key:probe})


def job(root,host,key,seed,g):
    assert host=='original' and seed in BANKS and g==CARDS[SEEDS.index(seed)]
    a=CELLS[key]
    meta=metadata(a)
    d=json.loads(meta.read_bytes())
    assert d['program']==digest(Path(__file__)) and d['base']==EVAL==digest(HERE/'evaluate.py')
    assert d['design']==PLAN==digest(HERE/'AIM_REDUCED_CN.md')
    assert d['stage']=='x'+str(a) and d['seeds']==list(SEEDS) and list(d['models'])==[key]
    y=d['models'][key]
    path=endpoint(root,key)
    h=digest(path)
    raw=load(path)
    assert y==dict(**raw['diagnostic'],sha=h,gpu=CARDS)
    assert (y['key'],y['name'],y['donor'],y['panel'])==(key,naming('j',a)[1],BASES[a][0],PIN)
    assert raw['actor_state_dict'][STD].tolist()==d['probe'][key]['donated']
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(key+x)).exists() for x in ('.json','-summary.json'))
    return folder,path,h,digest(meta),BANKS[seed]


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==6:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5])))
    elif len(sys.argv)==3:
        assert sys.argv[2]=='reference'
        print(json.dumps(original(root,old_panel()),indent=2,allow_nan=False))
    else:
        assert len(sys.argv)==4 and sys.argv[2] in ['x'+str(a) for a in AGES] and sys.argv[3] in ('create','check')
        print(json.dumps(build(root,int(sys.argv[2][1:]),sys.argv[3]=='create'),indent=2,allow_nan=False))
