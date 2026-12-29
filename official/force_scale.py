"""Secondary comparison at 92k. All outcomes on one evaluation GPU with a fixed 0.6 multiplier."""
from pathlib import Path
import json
import sys
import torch
from actor_audit import inputs,network
from noise_cross import behavior,validate
from noise_grid import EVAL
from dose_source import BASE,BANKS,MULT,CARDS,SEEDS,STD,identical
from state_risk import load,digest
import force_source as first
import force_post_source as second
import twin_scale as old

HERE=Path(__file__).resolve().parent
PLANS={'FORCE_DATA_CN.md':'66cd7738517028cf0e26b68ccada6f673edbac3e809614cf3cb779d1cbf4ec55',
       'force_source.py':'f4cc25dc366c58d925b77adab30e6e0ce346a98ef414694f5982bd4b98a5156a',
       'force_post_source.py':'6abe9469446bbf0d1df9aca466bf881715861f6407a65e212449941de20940fb',
       'twin_scale.py':'76e44c0c985663ee51ddf10fa7575f87f8b385407afb9f40836d71f1a6cc76cb'}
CONTROLS=('stayfresh','stayback')
ARMS=(*CONTROLS,*second.ARMS)
assert ARMS==('stayfresh','stayback','forcefresh','forcestay')
END=dict.fromkeys(ARMS,92)
CELLS={f'k105{m}92':m for m in ARMS}
PREVIOUS='d113ff003621230c75f534e7de59d1fc9b77087c9c14f4cfb3eeb3ca102691d0'


def parent(m):
    assert m in ARMS
    return old.parent(m) if m in CONTROLS else second


def prior(key):
    assert CELLS[key] in CONTROLS
    n='v97'+CELLS[key]+'92'
    assert old.CELLS[n]==CELLS[key]
    return n


def evaluation(key,seed):
    assert seed in SEEDS and key in CELLS
    if CELLS[key] in CONTROLS and CARDS[SEEDS.index(seed)]==1:
        return prior(key)
    return key


def label(m):
    return parent(m).key(END[m]-4,m,END[m])


assert MULT==.6 and CARDS==[0,0,1,0,1] and tuple(BANKS)==tuple(SEEDS)


def metadata(key):
    return Path('forceScale105'+CELLS[key]+'.json')


def endpoint(root,key):
    assert key in CELLS
    dest=root/'forceScale105'/key/f'model_{END[CELLS[key]]}000.pt'
    assert dest.resolve()==root.resolve()/'forceScale105'/key/dest.name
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
    plan='FORCE_DATA_CN.md'
    assert all(digest(HERE/k)==v for k,v in PLANS.items())
    assert digest(HERE/plan)==PLANS[plan] and digest(HERE/'evaluate.py')==EVAL
    return dict(collector=digest(Path(parent(m).__file__)),design=PLANS[plan],base=EVAL,
                program=digest(Path(__file__)),seeds=list(SEEDS),stage=m)


def make(root,m,save):
    torch.manual_seed(105092)
    key=f'k105{m}{END[m]}'
    diag=stamp(key)
    lib=parent(m)
    name=label(m)
    path,train=lib.source(root,name)
    assert train['age']==END[m]*1000 and train['entropy_on']==4000 and not train['entropy_off']
    assert digest(path)==train['sha']
    assert train['dataset']==m
    if m in CONTROLS:
        before=prior(key)
        past=old.make(root,m,False)
        assert past==json.loads(old.metadata(before).read_bytes()) and train==past['train']
        assert digest(HERE/'twinScaleCheck97.json')==PREVIOUS
    else:
        assert train['copies']==first.DIGEST==second.DATA
        assert train['parent']==json.loads((HERE/f"next97{train['origin']}88.json").read_bytes())['actor']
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
            source=old.endpoint(root,before)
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
