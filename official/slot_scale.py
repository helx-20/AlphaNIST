"""Apply the registered noise fraction to the two fixed-proposal trajectories."""
from pathlib import Path
import json,sys
import torch
from actor_audit import inputs,network
from dose_source import BASE,BANKS,MULT,CARDS,SEEDS,STD,identical
from noise_grid import EVAL
from noise_cross import behavior,validate
from state_risk import digest,load
from fixed_panel import PLAIN,FORK,AGES,label,reference
from fixed_five import verify
import fixed_source as src

HERE=Path(__file__).resolve().parent
GATE='8dea0526da7f34b56b618e98062af308b3b666845d54bca89960b3a327a04c3e'
STAGES={"a":["j80p73","j80s73","j80p74","j80s74"],"b":["j80p75","j80s75","j80p76","j80s76"],"c":["j80p77","j80s77","j80p78","j80s78"],"d":["j80p79","j80s79","j80p80","j80s80"]}
KIND={'p':PLAIN,'s':FORK}
ACTIVE={k:(KIND[k[3]],int(k[4:])) for keys in STAGES.values() for k in keys}
CELLS={k:label(*v) for k,v in ACTIVE.items()}
assert len(CELLS)==len(set(CELLS.values()))==sum(map(len,STAGES.values()))==16
assert set(ACTIVE.values())=={(m,a) for m in KIND.values() for a in AGES}


def metadata(stage):
    assert stage in STAGES
    return Path(f'slot80{stage}.json')


def point(a):
    p=reference(a)
    assert digest(p)==digest(HERE/p.name)
    row=json.loads(p.read_bytes())
    verify(row)
    assert row['ages']==[a] and row['order']==[label(m,a) for m in KIND.values()]
    assert row['gate']==GATE==digest(HERE/src.GATE)
    for m in KIND.values():
        k=label(m,a)
        v=row['training'][k]
        assert v['sha']==row['totals'][k]['sha']
        assert v['fixed_tag']==m and v['gate']==GATE and v['age']==a*1000
        assert v['entropy_on']==((a-73)%4+1)*1000 and v['entropy_off']==0
        assert all(src.device(k,s)==g for s,g in zip(SEEDS,CARDS,strict=True))
    return row


def anchors(stage):
    return {reference(a).name:digest(reference(a)) for a in sorted({ACTIVE[k][1] for k in STAGES[stage]})}


def value(root,key):
    m,a=ACTIVE[key]
    name=CELLS[key]
    orig,row=src.source(root,name)
    assert orig.name==f'model_{a}000.pt' and digest(orig)==row['sha']
    assert json.loads(json.dumps(row,allow_nan=False))==point(a)['training'][name]
    return orig,row


def spec(key,actor,h):
    clone={k:t.clone() for k,t in actor.items()}
    assert clone[STD].shape==(8,) and (clone[STD]>0).all() and clone[STD].isfinite().all()
    clone[STD].mul_(MULT)
    return dict(diagnostic=dict(key=key,name=CELLS[key],source=h,multiplier=MULT),actor_state_dict=clone)


def endpoint(root,key):
    assert key in CELLS
    p=root/'slot80'/key/f'model_{int(key[-2:])}000.pt'
    assert p.resolve()==root.resolve()/'slot80'/key/p.name
    return p


def make(root,stage,save):
    assert digest(HERE/'evaluate.py')==EVAL
    torch.manual_seed(75156)
    obs,sets,src=inputs(root,BASE)
    obs=obs[sets['uniform']]
    assert len(obs)==9600
    net=network(obs)
    jobs={}
    probe={}
    with torch.inference_mode():
        for key in STAGES[stage]:
            orig,d=value(root,key)
            s=load(orig)['actor_state_dict']
            native,mu=behavior(net,obs,s)
            expected=spec(key,s,d['sha'])
            p=endpoint(root,key)
            if save and not p.exists():
                p.parent.mkdir(parents=True,exist_ok=True)
                with p.open('xb') as f:
                    torch.save(expected,f)
            v=load(p)
            validate(v,expected)
            y=v['actor_state_dict']
            changed,replay=behavior(net,obs,y)
            assert identical(mu,replay) and identical(s[STD]*MULT,y[STD])
            assert native['mean']==changed['mean']
            jobs[key]=dict(**expected['diagnostic'],sha=digest(p),gpu=CARDS)
            probe[key]=dict(native=native,changed=changed,sigma=s[STD].tolist(),scaled=y[STD].tolist())
    assert len({j[k] for j in jobs.values() for k in ('sha','source')})==len(jobs)*2
    return dict(stage=stage,original=anchors(stage),gate=GATE,program=digest(HERE/'slot_scale.py'),base=EVAL,models=jobs,
                n=len(obs),inputs=src,seeds=list(SEEDS),probe=probe)


def job(root,host,key,seed,g):
    assert host=='original' and seed in BANKS and g==CARDS[SEEDS.index(seed)]
    stage,=[n for n,v in STAGES.items() if key in v]
    meta=metadata(stage)
    d=json.loads(meta.read_bytes())
    assert d['program']==digest(HERE/'slot_scale.py') and d['base']==EVAL==digest(HERE/'evaluate.py')
    assert d['stage']==stage and d['seeds']==list(SEEDS) and set(d['models'])==set(STAGES[stage])
    assert d['original']==anchors(stage) and d['gate']==GATE
    assert d['models'][key]['source']==point(ACTIVE[key][1])['training'][CELLS[key]]['sha']
    y=d['models'][key]
    path=endpoint(root,key)
    h=digest(path)
    raw=load(path)
    assert y==dict(**raw['diagnostic'],sha=h,gpu=CARDS)
    assert (y['multiplier'],y['key'],y['name'])==(MULT,key,CELLS[key])
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(key+x)).exists() for x in ('.json','-summary.json'))
    return folder,path,h,digest(meta),BANKS[seed]


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==6:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5])))
    else:
        assert len(sys.argv)==4 and sys.argv[3] in ('create','check')
        print(json.dumps(make(root,sys.argv[2],sys.argv[3]=='create'),indent=2,allow_nan=False))
