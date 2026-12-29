"""Registered secondary 0.6 inference-only comparison at 100,000. No policy update."""
from pathlib import Path
import json
import sys
import torch
from actor_audit import inputs,network
from noise_cross import behavior,validate
from noise_grid import EVAL
from dose_source import BASE,BANKS,MULT,CARDS,SEEDS,STD,identical
from state_risk import load,digest
import seven_source as original
import hundred_scale as control
CONTROLS=tuple(control.ARMS)
assert CONTROLS==('plain','stayfresh','stayback')

def parent(m):
    assert m in ARMS
    return control.parent(m) if m in CONTROLS else original

def label(m):
    return parent(m).key(96,m,100)


HERE=Path(__file__).resolve().parent
PLANS={'SEVEN_SCALE_CN.md':'7dd492d1183519b44e35e1c89517c226eeadfdf53e195ad4b5b93809f5b919f2',
       'hundred_scale.py':'a3bfdf8159b1409e80600c00fb64b051be946fd050542a6150d3043931eb2238',
       'SEVEN_RUN_CN.md':'364162c4b00009f94d0f1b75f70990850de1e7369dd16b452d01bc34bd00e28d',
       'seven_source.py':'589463377e58596f2bee062216b12503402ece8c32282f29a7136406ada6e466'}
ARMS=(*CONTROLS,*original.ARMS)
CELLS={'v797'+m+'100':m for m in ARMS}
assert MULT==.6 and CARDS==[0,0,1,0,1] and tuple(BANKS)==tuple(SEEDS)


def prior(key):
    assert CELLS[key] in CONTROLS
    n='v103'+CELLS[key]+'100'
    assert control.CELLS[n]==CELLS[key]
    return n


def evaluation(key,seed):
    assert key in CELLS and seed in SEEDS
    return prior(key) if CELLS[key] in CONTROLS and CARDS[SEEDS.index(seed)]==1 else key


def metadata(key):
    return Path('sevenScale97'+CELLS[key]+'.json')


def endpoint(root,key):
    assert key in CELLS
    dest=root/'sevenScale97'/key/'model_100000.pt'
    assert dest.resolve()==root.resolve()/'sevenScale97'/key/dest.name
    return dest


def spec(key,actor,sha):
    name=label(CELLS[key])
    out={k:v.clone() for k,v in actor.items()}
    sigma=out[STD]
    assert sigma.shape==(8,) and torch.isfinite(sigma).all() and (sigma>0).all()
    sigma.mul_(MULT)
    return dict(diagnostic=dict(key=key,name=name,source=sha,multiplier=MULT),actor_state_dict=out)


def stamp(key):
    m=CELLS[key]
    plan='SEVEN_SCALE_CN.md'
    assert all(digest(HERE/k)==v for k,v in PLANS.items())
    assert digest(HERE/plan)==PLANS[plan] and digest(HERE/'evaluate.py')==EVAL
    return dict(collector=digest(Path(parent(m).__file__)),design=PLANS[plan],base=EVAL,
                program=digest(Path(__file__)),seeds=list(SEEDS),stage=m)


def make(root,m,save):
    torch.manual_seed(970101)
    key='v797'+m+'100'
    diag=stamp(key)
    lib=parent(m)
    name=label(m)
    path,train=lib.source(root,name)
    assert train['age']==100000 and train['entropy_on']==4000 and not train['entropy_off']
    assert digest(path)==train['sha']
    assert train['dataset']==m
    if m in CONTROLS:
        before=prior(key)
        past=control.make(root,m,False)
        assert past==json.loads(control.metadata(before).read_bytes()) and past['train']==train
    else:
        assert train['parent']==json.loads((HERE/original.bags.names(m,96)[0]).read_bytes())['actor']
    assert [lib.device(name,k) for k in SEEDS]==CARDS
    x,sets,src=inputs(root,BASE)
    x=x[sets['uniform']]
    assert len(x)==9600
    policy=network(x)
    actor=load(path)['actor_state_dict']
    dest=endpoint(root,key)
    with torch.inference_mode():
        expect=spec(key,actor,train['sha'])
        if m in CONTROLS:
            source=control.endpoint(root,before)
            expect['diagnostic']['key']=before
            if save and not dest.exists():
                dest.parent.mkdir(parents=True,exist_ok=True)
                with dest.open('xb') as f:
                    f.write(source.read_bytes())
            assert digest(dest)==digest(source)==past['models'][before]['sha']
        elif save and not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open('xb') as f:
                torch.save(expect,f)
        stored=load(dest)
        validate(stored,expect)
        aug=stored['actor_state_dict']
        a,u=behavior(policy,x,actor)
        b,v=behavior(policy,x,aug)
        assert identical(u,v) and a['mean']==b['mean'] and identical(actor[STD]*MULT,aug[STD])
    result=dict(**expect['diagnostic'],sha=digest(dest),gpu=[1]*5)
    probe=dict(native=a,changed=b,sigma=actor[STD].tolist(),donated=aug[STD].tolist())
    return dict(**diag,models={key:result},n=len(x),inputs=src,probe={key:probe},train=train)


def job(root,host,key,seed,g):
    assert host=='original' and seed in BANKS and g==1 and evaluation(key,seed)==key
    f=metadata(key)
    d=json.loads(f.read_bytes())
    for k,v in stamp(key).items():
        assert d[k]==v
    assert list(d['models'])==[key] and d['train'].get('dataset','plain')==CELLS[key]
    y=d['models'][key]
    path=endpoint(root,key)
    raw=load(path)
    assert y==dict(**raw['diagnostic'],sha=digest(path),gpu=[1]*5)
    assert (y['key'],y['name'],y['source'],y['multiplier'])==(prior(key) if CELLS[key] in CONTROLS else key,label(CELLS[key]),d['train']['sha'],MULT)
    assert raw['actor_state_dict'][STD].tolist()==d['probe'][key]['donated']
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(key+t)).exists() for t in ('.json','-summary.json'))
    return folder,path,y['sha'],digest(f),BANKS[seed]


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==6:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5])))
    else:
        assert len(sys.argv)==4 and sys.argv[2] in ARMS and sys.argv[3] in ('create','check')
        print(json.dumps(make(root,sys.argv[2],sys.argv[3]=='create'),indent=2,allow_nan=False))
