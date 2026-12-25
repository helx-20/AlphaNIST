"""Frozen-policy 0.6 follow-up. No replacement of the original two endpoint contrasts."""
from pathlib import Path
import json,sys
import torch
from actor_audit import inputs,network
from dose_source import BASE,BANKS,MULT,CARDS,SEEDS,STD,identical
from noise_grid import EVAL
from noise_cross import behavior,validate
from state_risk import digest,load
from sprint_panel import ARMS,AGES,label,origin

HERE=Path(__file__).resolve().parent
SOURCE='5f6ea3707863f4b9b915b37ef0e3d299c86e9479f15e348e4d869dbe2abd2b2f'
FULL=Path('sprintFull80.json')
STAGES={"a":["j76s73","j76r73"],"b":["j76s74","j76r74","j76s75","j76r75","j76s76"],"c":["j76s77","j76r77","j76s78","j76r78","j76s79","j76r79"],"d":["j76p73","j76p74","j76p75","j76p77","j76p78","j76p79"]}
KIND=dict(zip(('r','p','s'),ARMS,strict=True))
ACTIVE={k:(KIND[k[3]],int(k[4:])) for keys in STAGES.values() for k in keys}
CELLS={k:label(*v) for k,v in ACTIVE.items()}
KNOWN={'z76r76':('plain',76),'z76p76':('price',76),'z76r80':('plain',80),
       'z76p80':('price',80),'z76s80':('sprint',80)}
assert len(CELLS)==len(set(CELLS.values()))==sum(map(len,STAGES.values()))==19
assert set(ACTIVE.values())|set(KNOWN.values())=={(m,a) for m in ARMS for a in AGES}


def metadata(stage):
    assert stage in STAGES
    return Path(f'probe76{stage}.json')


def source_record():
    assert digest(FULL)==SOURCE==digest(HERE/FULL)
    return json.loads(FULL.read_bytes())


def value(root,key):
    m,a=ACTIVE[key]
    name=CELLS[key]
    src=origin(m,a)
    orig,row=src.source(root,name)
    assert orig.name==f'model_{a}000.pt' and digest(orig)==row['sha']
    assert row['age']==a*1000 and row['entropy_on']==((a-73)%4+1)*1000 and not row['entropy_off']
    assert all(src.device(name,s)==g for s,g in zip(SEEDS,CARDS,strict=True))
    assert json.loads(json.dumps(row,allow_nan=False))==source_record()['training'][name]
    return orig,row


def spec(key,actor,h):
    clone={k:t.clone() for k,t in actor.items()}
    assert clone[STD].shape==(8,) and (clone[STD]>0).all() and clone[STD].isfinite().all()
    clone[STD].mul_(MULT)
    return dict(diagnostic=dict(key=key,name=CELLS[key],source=h,multiplier=MULT),actor_state_dict=clone)


def endpoint(root,key):
    assert key in CELLS
    p=root/'dose76'/key/f'model_{int(key[-2:])}000.pt'
    assert p.resolve()==root.resolve()/'dose76'/key/p.name
    return p


def make(root,stage,save,parents=None):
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
            orig,d=value(root,key) if parents is None else parents[key]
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
    return dict(stage=stage,original=SOURCE,program=digest(HERE/'probe_scale.py'),base=EVAL,models=jobs,
                n=len(obs),inputs=src,seeds=list(SEEDS),probe=probe)


def job(root,host,key,seed,g):
    assert host=='original' and seed in BANKS and g==CARDS[SEEDS.index(seed)]
    stage,=[n for n,v in STAGES.items() if key in v]
    meta=metadata(stage)
    d=json.loads(meta.read_bytes())
    assert d['program']==digest(HERE/'probe_scale.py') and d['base']==EVAL==digest(HERE/'evaluate.py')
    assert d['stage']==stage and d['seeds']==list(SEEDS) and set(d['models'])==set(STAGES[stage])
    assert d['original']==SOURCE and d['models'][key]['source']==source_record()['training'][CELLS[key]]['sha']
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
