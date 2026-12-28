"""Secondary 0.6 inference-only comparison after 2,000 updates at 86,000. No policy update."""
from pathlib import Path
import json
import sys
import torch
from actor_audit import inputs,network
from noise_cross import behavior,validate
from noise_grid import EVAL
from dose_source import BASE,BANKS,MULT,CARDS,SEEDS,STD,identical
from state_risk import load,digest
import joint_source as original

HERE=Path(__file__).resolve().parent
PLANS={'PACKET_SCALE_CN.md':'6e899b75b091f3548fa7f6d8b5201372551ca5aabac450c58d5c4af08b58741a','BALANCE_TRAIN_CN.md':'9b5538ad53f84a9414804bfad9db5428884280c0c67e554fe513e20c50decd3f','BALANCE_DENSE_CN.md':'42e0d3fc9ca304875c21ae342f566d5c0952ac2485ae227eecb4fff66f7d39c8','joint_source.py':'777a4a7b504b6f5748adb9691121493d837b4b8b793d1ec7e06feef9b2735dd1','packet_source.py':'70d856b514e904d6f99d151c1ddad036928326319df4b39bcf5bd61a6ce9025a'}
ARMS=('plain','formed','mixed','deepbag','dbalance','dshuffle')
assert ARMS==tuple(original.ARMS)
CELLS={'p97'+m+'86':m for m in ARMS}
assert MULT==.6 and CARDS==[0,0,1,0,1] and tuple(BANKS)==tuple(SEEDS)


def metadata(key):
    return Path('packetScale97'+CELLS[key]+'.json')


def endpoint(root,key):
    assert key in CELLS
    dest=root/'packetScale97'/key/'model_86000.pt'
    assert dest.resolve()==root.resolve()/'packetScale97'/key/dest.name
    return dest


def spec(key,actor,sha):
    name=original.key(84,CELLS[key],86)
    out={k:v.clone() for k,v in actor.items()}
    sigma=out[STD]
    assert sigma.shape==(8,) and torch.isfinite(sigma).all() and (sigma>0).all()
    sigma.mul_(MULT)
    return dict(diagnostic=dict(key=key,name=name,source=sha,multiplier=MULT),actor_state_dict=out)


def stamp(key):
    m=CELLS[key]
    assert all(digest(HERE/k)==v for k,v in PLANS.items()) and digest(HERE/'evaluate.py')==EVAL
    return dict(pins=PLANS,base=EVAL,program=digest(Path(__file__)),seeds=list(SEEDS),stage=m)


def make(root,m,save):
    torch.manual_seed(971286)
    key='p97'+m+'86'
    diag=stamp(key)
    lib=original
    name=lib.key(84,m,86)
    path,train=lib.source(root,name)
    assert train['age']==86000 and train['entropy_on']==2000 and not train['entropy_off']
    assert digest(path)==train['sha'] and train['dataset']==m and train['parent']=='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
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
    assert host=='original' and seed in BANKS and g==CARDS[SEEDS.index(seed)]
    f=metadata(key)
    d=json.loads(f.read_bytes())
    for k,v in stamp(key).items():
        assert d[k]==v
    assert list(d['models'])==[key] and d['train']['dataset']==CELLS[key]
    y=d['models'][key]
    path=endpoint(root,key)
    raw=load(path)
    assert y==dict(**raw['diagnostic'],sha=digest(path),gpu=CARDS)
    assert (y['key'],y['name'],y['source'],y['multiplier'])==(key,original.key(84,CELLS[key],86),d['train']['sha'],MULT)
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
