"""Registered secondary 0.6 inference-only comparison at 104/108/112/116k. No policy update."""
from pathlib import Path
import json
import sys
import torch
from actor_audit import inputs,network
from noise_cross import behavior,validate
from noise_grid import EVAL
from dose_source import BASE,BANKS,MULT,CARDS,SEEDS,STD,identical
from state_risk import load,digest
import road_source as original


HERE=Path(__file__).resolve().parent
PLANS={'ROAD_PLAN_CN.md':'64de07fef498abbfe54a3d6918446233aebbdd46e4f1c780fefd1aadb23dc82c',
       'road_source.py':'578c9c481618bc5ee5cac48b2143d9762fc0aefdc243a7994669e8e5a9c08f1b'}
ENDS=(104,108,112,116)
ARMS=tuple(original.ARMS)
CELLS={'v117'+m+str(a):m+str(a) for a in ENDS for m in ARMS}
assert MULT==.6 and CARDS==[0,0,1,0,1] and tuple(BANKS)==tuple(SEEDS)


def label(stage):
    assert 'v117'+stage in CELLS
    a=int(stage[-3:])
    return original.key(a-4,stage[:-3],a)


def evaluation(key,seed):
    assert key in CELLS and seed in SEEDS
    return key


def metadata(key):
    return Path('roadScale117'+CELLS[key]+'.json')


def endpoint(root,key):
    assert key in CELLS
    dest=root/'roadScale117'/key/f'model_{key[-3:]}000.pt'
    assert dest.resolve()==root.resolve()/'roadScale117'/key/dest.name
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
    plan='ROAD_PLAN_CN.md'
    assert all(digest(HERE/k)==v for k,v in PLANS.items())
    assert digest(HERE/plan)==PLANS[plan] and digest(HERE/'evaluate.py')==EVAL
    return dict(collector=digest(Path(original.__file__)),design=PLANS[plan],base=EVAL,
                program=digest(Path(__file__)),seeds=list(SEEDS),stage=m)


def make(root,m,save):
    torch.manual_seed(1171166)
    key='v117'+m
    diag=stamp(key)
    lib=original
    name=label(m)
    path,train=lib.source(root,name)
    assert train['age']==int(m[-3:])*1000 and train['entropy_on']==4000 and not train['entropy_off']
    assert digest(path)==train['sha']
    arm=m[:-3]
    k=int(m[-3:])-4
    assert train['dataset']==arm
    assert train['parent']==json.loads((HERE/original.bags.names(arm,k)[0]).read_bytes())['actor']
    assert [lib.device(name,k) for k in SEEDS]==CARDS
    x,sets,src=inputs(root,BASE)
    x=x[sets['uniform']]
    assert len(x)==9600
    policy=network(x)
    actor=load(path)['actor_state_dict']
    dest=endpoint(root,key)
    with torch.inference_mode():
        expect=spec(key,actor,train['sha'])
        if save and not dest.exists():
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
    assert list(d['models'])==[key] and d['train'].get('dataset','plain')==CELLS[key][:-3]
    y=d['models'][key]
    path=endpoint(root,key)
    raw=load(path)
    assert y==dict(**raw['diagnostic'],sha=digest(path),gpu=[1]*5)
    assert (y['key'],y['name'],y['source'],y['multiplier'])==(key,label(CELLS[key]),d['train']['sha'],MULT)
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
        assert len(sys.argv)==4 and 'v117'+sys.argv[2] in CELLS and sys.argv[3] in ('create','check')
        print(json.dumps(make(root,sys.argv[2],sys.argv[3]=='create'),indent=2,allow_nan=False))
