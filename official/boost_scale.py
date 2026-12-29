"""Secondary comparison at 88k. All outcomes on one evaluation GPU with a fixed 0.6 multiplier."""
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
import boost_source as second
import dense_scale as old

HERE=Path(__file__).resolve().parent
PLANS={'BOOST_DATA_CN.md':'f258e963c119a97d6e1e8970760808b67f4e638a69308a320e24c71b08560ed9',
       'force_source.py':'f4cc25dc366c58d925b77adab30e6e0ce346a98ef414694f5982bd4b98a5156a',
       'boost_source.py':'2cc615fa90802a072d1978577c1e8d33cb7f73dd8801191f44652757004fdef4',
       'dense_scale.py':'51c1609f0f8ff34e53db445112f6d6fa7f03b4497ed55fd6453f6028dd08eaa0'}
CONTROLS=('backmild','backdeep')
ARMS=('backmild','forceback','backdeep','boostback')
END=dict.fromkeys(ARMS,88)
CELLS={f'b105{m}88':m for m in ARMS}
PREVIOUS='a91122c6269a44e2bba7c57556b12e573ac6b4ef969a2a39e0badda5d4aabb9b'


def parent(m):
    assert m in ARMS
    if m in CONTROLS:
        return old.native(m)
    return first if m=='forceback' else second


def prior(key):
    assert CELLS[key] in CONTROLS
    n='u97'+CELLS[key]+'88'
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
    return Path('boostScale105'+CELLS[key]+'.json')


def endpoint(root,key):
    assert key in CELLS
    dest=root/'boostScale105'/key/f'model_{END[CELLS[key]]}000.pt'
    assert dest.resolve()==root.resolve()/'boostScale105'/key/dest.name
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
    plan='BOOST_DATA_CN.md'
    assert all(digest(HERE/k)==v for k,v in PLANS.items())
    assert digest(HERE/plan)==PLANS[plan] and digest(HERE/'evaluate.py')==EVAL
    return dict(collector=digest(Path(parent(m).__file__)),design=PLANS[plan],base=EVAL,
                program=digest(Path(__file__)),seeds=list(SEEDS),stage=m)


def make(root,m,save):
    torch.manual_seed(105789)
    key=f'b105{m}{END[m]}'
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
        assert digest(HERE/'denseScaleCheck97all.json')==PREVIOUS
    else:
        assert train['copies']==lib.DIGEST and train['code']==lib.REV
    assert train['recovery'] and train['parent']=='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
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
