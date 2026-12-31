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
import phase_source as original

HERE=Path(__file__).resolve().parent
PLANS={'PICK_PHASE_CN.md':'1e1dff8fbc5bff915f8b7ce244f07f9b92f336c9e7eff888101f22a98d473148',
       'pick_phase_build.py':'2f555eaff7a055913617ad9494a3ecf303480ec4ed3aa1f7ea6389b197740798',
       'pickLong118wpick86.json':'6ed664eef361f2bbbcd242faf6a3833823c20b26a09b8eef4a98e13b123a7530',
       'pickLong118mixed86.json':'72dbd4c4fb8df3b2d049371ec135fd3eb91028c0b1a604973b3fa7862109acb2'}
ENDS=(87,88)
ARMS={'X':'phasewr','Y':'phaserw'}
CELLS={'zy'+m.lower()+v.lower()+str(a):m+v+str(a) for a in ENDS for m in ARMS for v in ('N' if a==87 else 'NS')}
assert MULT==.6 and CARDS==[0,0,1,0,1] and tuple(BANKS)==tuple(SEEDS) and len(CELLS)==6


def ratio(key):
    return dict(N=1.,S=.6)[CELLS[key][1]]


def native(stage):
    assert stage in CELLS.values()
    return original.key(86,ARMS[stage[0]],int(stage[2:])),original


def label(stage):
    return native(stage)[0]


def key(stage):
    name='zy'+stage.lower()
    assert CELLS[name]==stage
    return name


def evaluation(key,seed):
    assert key in CELLS and seed in SEEDS
    return key


def metadata(key):
    return Path('phaseEval118'+CELLS[key]+'.json')


def endpoint(root,key):
    assert key in CELLS
    dest=root/'phaseEval118'/key/f'model_{key[-2:]}000.pt'
    assert dest.resolve()==root.resolve()/'phaseEval118'/key/dest.name
    return dest


def spec(key,actor,sha):
    name=label(CELLS[key])
    out={k:v.clone() for k,v in actor.items()}
    sigma=out[STD]
    assert sigma.shape==(8,) and torch.isfinite(sigma).all() and (sigma>0).all()
    sigma.mul_(ratio(key))
    return dict(diagnostic=dict(key=key,name=name,source=sha,multiplier=ratio(key)),actor_state_dict=out)


def stamp(key):
    m=CELLS[key]
    plan='PICK_PHASE_CN.md'
    assert all(digest(HERE/k)==v for k,v in PLANS.items())
    assert digest(HERE/plan)==PLANS[plan] and digest(HERE/'evaluate.py')==EVAL
    return dict(collector=digest(Path(original.__file__)),design=PLANS[plan],base=EVAL,
                program=digest(Path(__file__)),seeds=list(SEEDS),stage=m)


def make(root,m,save):
    torch.manual_seed(118828)
    key='zy'+m.lower()
    diag=stamp(key)
    name,lib=native(m)
    path,train=lib.source(root,name)
    a=int(m[2:])
    assert train['age']==a*1000 and not train['entropy_off']
    assert train['entropy_on']==(a-86)*1000
    assert digest(path)==train['sha'] and path.name==f'model_{a}000.pt'
    assert train.get('dataset','plain')==ARMS[m[0]]
    parent=original.PARENTS[ARMS[m[0]]]
    receipt=HERE/f'pickLong118{parent}86.json'
    assert train['parent']==json.loads(receipt.read_bytes())['actor']
    assert train['receipt']==digest(receipt)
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
        assert identical(u,v) and a['mean']==b['mean'] and identical(actor[STD]*ratio(key),aug[STD])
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
    assert (y['key'],y['name'],y['source'],y['multiplier'])==(key,label(CELLS[key]),d['train']['sha'],ratio(key))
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
