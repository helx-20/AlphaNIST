"""One exploratory midpoint between 0.4 and 0.6. Keep the six-scale selection intact."""
from pathlib import Path
import json,sys
import torch
from actor_audit import inputs,network
from five_banks import BANKS,BASE
from fixed_five import SEEDS
from noise_grid import HERE,EVAL,PINS,CARDS,sources,FILE
from noise_cross import behavior,validate
from policy_probe import STD,identical
from state_risk import digest,load

FILE2=Path('half78.json')
HALF={'h78r':'r','h78o':'o'}
GRID_SHA='0bd1e7b4331382efd8c4d6b9eb704357d2db9c89cb97bda95a9cda6c1a73defe'


def endpoint(root,k):
    assert k in HALF
    p=root/'half78'/k/'model_84000.pt'
    assert p.resolve()==root.resolve()/'half78'/k/p.name
    return p


def make(root,create):
    assert digest(FILE)==GRID_SHA and digest(HERE/'evaluate.py')==EVAL
    initial=sources(root)
    torch.manual_seed(75156)
    obs,sets,src=inputs(root,BASE)
    obs=obs[sets['uniform']]
    net=network(obs)
    jobs={}
    probe={}
    with torch.inference_mode():
        for k,m in HALF.items():
            actor=load(initial[m][0])['actor_state_dict']
            native,mu=behavior(net,obs,actor)
            state={name:t.clone() for name,t in actor.items()}
            state[STD]=actor[STD]*.5
            assert state[STD].shape==(8,) and (state[STD]>0).all()
            meta=dict(key=k,source=PINS[m],multiplier=.5)
            package=dict(diagnostic=meta,actor_state_dict=state)
            p=endpoint(root,k)
            if create and not p.exists():
                p.parent.mkdir(parents=True,exist_ok=True)
                with p.open('xb') as f:
                    torch.save(package,f)
            data=load(p)
            validate(data,package)
            y=data['actor_state_dict']
            after,mu2=behavior(net,obs,y)
            assert identical(mu2,mu) and identical(y[STD]*2,actor[STD])
            assert after['mean']==native['mean']
            jobs[k]=dict(**meta,sha=digest(p),gpu=CARDS[m])
            probe[k]=dict(native=native,changed=after,scaled=y[STD].tolist())
    assert len({v['sha'] for v in jobs.values()}|set(PINS.values()))==4 and len(obs)==9600
    return dict(grid=GRID_SHA,program=digest(HERE/'half_source.py'),base=EVAL,models=jobs,
                n=len(obs),inputs=src,seeds=list(SEEDS),probe=probe)


def job(root,host,k,seed,g):
    m=HALF[k]
    assert host=='original' and seed in BANKS and g==CARDS[m][SEEDS.index(seed)]
    s=json.loads(FILE2.read_bytes())
    assert s['program']==digest(HERE/'half_source.py') and s['base']==EVAL==digest(HERE/'evaluate.py')
    assert s['grid']==GRID_SHA==digest(FILE) and s['seeds']==list(SEEDS)
    path=endpoint(root,k)
    sha=digest(path)
    meta=dict(key=k,source=PINS[m],multiplier=.5)
    assert load(path)['diagnostic']==meta and s['models'][k]==dict(**meta,sha=sha,gpu=CARDS[m])
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(k+x)).exists() for x in ('.json','-summary.json'))
    return folder,path,sha,digest(FILE2),BANKS[seed]


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==6:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5])))
    else:
        assert len(sys.argv)==3 and sys.argv[2] in ('create','check')
        print(json.dumps(make(root,sys.argv[2]=='create'),indent=2,allow_nan=False))
