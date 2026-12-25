"""The sole additional action-scale diagnostic allowed by the sprint plan."""
import json,sys
from pathlib import Path
import torch
from actor_audit import inputs,network
from dose_source import BASE,BANKS,MULT,CARDS,SEEDS,STD,identical
from noise_grid import EVAL
from noise_cross import behavior,validate
from state_risk import digest,load
import sprint_source

ID='z76s80'
NATIVE='n80sprint80'
FILE=Path('sprintScale80.json')


def path(root):
    p=root/'dose76'/ID/'model_80000.pt'
    assert p.resolve()==root.resolve()/'dose76'/ID/p.name
    return p


def spec(actor,sha):
    copy={k:v.clone() for k,v in actor.items()}
    sigma=copy[STD]
    assert sigma.shape==(8,) and sigma.isfinite().all() and (sigma>0).all()
    sigma.mul_(MULT)
    return dict(diagnostic=dict(key=ID,name=NATIVE,source=sha,multiplier=MULT),actor_state_dict=copy)


def make(root,save):
    torch.manual_seed(75156)
    model,train=sprint_source.source(root,NATIVE)
    assert train['age']==80000 and train['entropy_on']==4000 and not train['entropy_off']
    assert digest(model)==train['sha'] and digest(sprint_source.HERE/'evaluate.py')==EVAL
    x,sets,files=inputs(root,BASE)
    x=x[sets['uniform']]
    assert len(x)==9600
    policy=network(x)
    actor=load(model)['actor_state_dict']
    dest=path(root)
    with torch.inference_mode():
        expect=spec(actor,train['sha'])
        if save and not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open('xb') as f:
                torch.save(expect,f)
        stored=load(dest)
        validate(stored,expect)
        changed=stored['actor_state_dict']
        a,u=behavior(policy,x,actor)
        b,v=behavior(policy,x,changed)
        assert identical(u,v) and a['mean']==b['mean'] and identical(actor[STD]*MULT,changed[STD])
    return dict(**expect['diagnostic'],stage='sprint',sha=digest(dest),program=digest(Path(__file__)),
                gate=train['gate'],base=EVAL,gpu=CARDS,seeds=list(SEEDS),n=len(x),inputs=files,
                probe=dict(native=a,changed=b,sigma=actor[STD].tolist(),scaled=changed[STD].tolist()))


def job(root,host,key,seed,g):
    assert host=='original' and key==ID and g==CARDS[SEEDS.index(seed)]
    d=json.loads(FILE.read_bytes())
    assert d['stage']=='sprint' and d['base']==EVAL and digest(Path(__file__))==d['program']
    assert d['gate']==digest(sprint_source.REPO/sprint_source.GATE)
    assert d['gpu']==CARDS and d['seeds']==list(SEEDS)
    assert (d['multiplier'],d['key'],d['name'])==(MULT,ID,NATIVE)
    p=path(root)
    assert d['sha']==digest(p) and d['sha']!=d['source']
    assert load(p)['diagnostic']=={k:d[k] for k in ('key','source','multiplier','name')}
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(ID+ext)).exists() for ext in ('.json','-summary.json'))
    return folder,p,d['sha'],digest(FILE),BANKS[seed]


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==6:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5])))
    else:
        assert len(sys.argv)==4 and sys.argv[2]=='sprint' and sys.argv[3] in ('create','check')
        print(json.dumps(make(root,sys.argv[3]=='create'),indent=2,allow_nan=False))
