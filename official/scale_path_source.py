"""Supplement the five earlier endpoints at the exact same relative action scale."""
from pathlib import Path
import json,sys
import torch
from actor_audit import inputs,network
from along_panel import control
import price_source,quad_source,renew_source,steady_source
from five_banks import BANKS,BASE
from fixed_five import SEEDS
from noise_cross import behavior,validate
from noise_grid import EVAL
from policy_probe import STD,identical
from state_risk import digest,load

HERE=Path(__file__).resolve().parent
MULT=.6
CARDS=[0,0,1,0,1]
MISSING=(73,74,75,77,78,79)
STAGES={f'pair{a}':(f'z76r{a}',f'z76p{a}') for a in MISSING}
STAGES['double']=tuple(f'z76q{a}' for a in (73,74,75))
CELLS={f'z76r{a}':control(a) for a in MISSING}
CELLS.update({f'z76p{a}':f'n{76 if a<76 else 80}price{a}' for a in MISSING})
CELLS.update({f'z76q{a}':f'n76quad{a}' for a in (73,74,75)})
assert set(CELLS)=={k for g in STAGES.values() for k in g}


def source(name):
    assert name in CELLS.values()
    if name.startswith('s'):
        return steady_source
    if name.startswith('n76quad'):
        return quad_source
    return renew_source if name.startswith('n76price') else price_source


def metadata(stage):
    assert stage in STAGES
    return Path(f'scalePath76{stage}.json')


def value(root,key):
    name=CELLS[key]
    age=int(key[-2:])*1000
    orig,row=source(name).source(root,name)
    assert orig.name==f'model_{age}.pt' and digest(orig)==row['sha']
    assert row['age']==age and row['entropy_on']==age-(72000 if age<76000 else 76000) and not row['entropy_off']
    assert source(name).device(name,SEEDS[0])==CARDS[0]
    assert all(source(name).device(name,s)==g for s,g in zip(SEEDS,CARDS,strict=True))
    assert len(row['first'])==len(row['initial'])==(4 if 'quad' in name else 2)
    assert [x['at'] for x in row['changes']]==([64000] if row['entropy_on']>=2000 else [])
    if 'price' in name:
        assert row['rule']=='price' and row['limit']==20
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
    return dict(stage=stage,program=digest(HERE/'scale_path_source.py'),base=EVAL,models=jobs,
                n=len(obs),inputs=src,seeds=list(SEEDS),probe=probe)


def job(root,host,key,seed,g):
    assert host=='original' and seed in BANKS and g==CARDS[SEEDS.index(seed)]
    stage,=[n for n,v in STAGES.items() if key in v]
    meta=metadata(stage)
    d=json.loads(meta.read_bytes())
    assert d['program']==digest(HERE/'scale_path_source.py') and d['base']==EVAL==digest(HERE/'evaluate.py')
    assert d['stage']==stage and d['seeds']==list(SEEDS) and set(d['models'])==set(STAGES[stage])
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
