"""Scale only the eight policy standard deviations. Check native provenance before each run."""
from pathlib import Path
import json
import sys
import torch
from actor_audit import inputs,network
from noise_cross import behavior,validate
from noise_grid import EVAL
from dose_source import BASE,BANKS,MULT,CARDS,SEEDS,STD,identical
from state_risk import load,digest
import pick_end_panel as original


HERE=Path(__file__).resolve().parent
PLANS={'PICK_END_CN.md':'260322b049ece340d1ae082b2a1d23a8a10c417d4872d3f6a49ed4480cffb232',
       'pick_end_panel.py':'018fc14be8ad24b0790cd349d3a9f461b1bdca69382818f811cb4db3a9d42c37',
       'pick_end_source.py':'8914e0ae3ca29cf9324caa87fbe6198fdaa06b8b070f228fa6d2af90dfd39f9d',
       'seven_panel.py':'2bf3fba6a2f9a28998e48d67b04d5841c87b92f7cede96c4c6b33810990ff100'}
ENDS=(92,)
ARMS=dict(zip(original.CODES,original.ARMS))
CELLS={'xe'+m.lower()+'92':m+'92' for m in ARMS}
assert MULT==.6 and CARDS==[0,0,1,0,1] and tuple(BANKS)==tuple(SEEDS) and len(CELLS)==4


def native(stage):
    assert stage in CELLS.values()
    return original.at(92,ARMS[stage[0]])


def label(stage):
    return native(stage)[0]


def key(stage):
    name='xe'+stage.lower()
    assert CELLS[name]==stage
    return name


def evaluation(key,seed):
    assert key in CELLS and seed in SEEDS
    return key


def metadata(key):
    return Path('pickEndScale118'+CELLS[key]+'.json')


def endpoint(root,key):
    assert key in CELLS
    dest=root/'pickEndScale118'/key/f'model_{key[-2:]}000.pt'
    assert dest.resolve()==root.resolve()/'pickEndScale118'/key/dest.name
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
    plan='PICK_END_CN.md'
    assert all(digest(HERE/k)==v for k,v in PLANS.items())
    assert digest(HERE/plan)==PLANS[plan] and digest(HERE/'evaluate.py')==EVAL
    return dict(collector=digest(Path(original.__file__)),design=PLANS[plan],base=EVAL,
                program=digest(Path(__file__)),seeds=list(SEEDS),stage=m)


def make(root,m,save):
    torch.manual_seed(118926)
    key='xe'+m.lower()
    diag=stamp(key)
    name,lib=native(m)
    path,train=lib.source(root,name)
    a=int(m[1:])
    assert train['age']==a*1000 and not train['entropy_off']
    assert train['entropy_on']==(4000 if m in ('P92','A92') else 2000)
    assert digest(path)==train['sha'] and path.name==f'model_{a}000.pt'
    assert train.get('dataset','plain')==ARMS[m[0]]
    if m[0] in 'WR':
        assert train['receipt']==digest(HERE/f"pickLong118{ARMS[m[0]]}{a-2}.json")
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
    result=dict(**expect['diagnostic'],sha=digest(dest),gpu=CARDS)
    probe=dict(native=a,changed=b,sigma=actor[STD].tolist(),donated=aug[STD].tolist())
    return dict(**diag,models={key:result},n=len(x),inputs=src,probe={key:probe},train=train)


def job(root,host,key,seed,g):
    assert host=='original' and seed in BANKS and g==CARDS[SEEDS.index(seed)] and evaluation(key,seed)==key
    f=metadata(key)
    d=json.loads(f.read_bytes())
    for k,v in stamp(key).items():
        assert d[k]==v
    assert list(d['models'])==[key] and d['train'].get('dataset','plain')==ARMS[CELLS[key][0]]
    y=d['models'][key]
    path=endpoint(root,key)
    raw=load(path)
    assert y==dict(**raw['diagnostic'],sha=digest(path),gpu=CARDS)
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
        assert len(sys.argv)==4 and sys.argv[2] in CELLS.values() and sys.argv[3] in ('create','check')
        print(json.dumps(make(root,sys.argv[2],sys.argv[3]=='create'),indent=2,allow_nan=False))
