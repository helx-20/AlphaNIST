"""Compare fixed global noise multipliers on one selected 92k policy."""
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
import apex_scale as previous

FACTOR={'four':.4,'five':.5,'raw':1.}
ARMS=tuple(FACTOR)
HERE=Path(__file__).resolve().parent
PLANS={'APEX_GRID_CN.md':'81ffafac1bd098708f4ca089c55be07ceb154572e54d7a253d5d73bd19fb88b0',
       'apex_scale.py':'ccd5feb5cdaf7eae248d8747a289aa6c0443cb9ed7ab6ef428b4d7bf039dd3e7',
       'apexScaleCheck97.json':'1068a065f3f4223592e30eff34fede0f96dd7e9b467d8f6ac08c6f8665a2dbe8',
       'sevenPoint92.json':'77476ef04494f7cbddfe481b083742b43fdef70ab7cd220e4beb2c8824d927bb'}
CELLS={'j797'+m+'92':m for m in ARMS}
SOURCE='stepwise'
NATIVE=previous.label(SOURCE)
SIX='u797stepwise92'
assert NATIVE=='q92stepwise92' and previous.CELLS[SIX]==SOURCE
assert MULT==.6 and CARDS==[0,0,1,0,1] and tuple(BANKS)==tuple(SEEDS)


def label(stage):
    assert stage in ARMS
    return NATIVE


def evaluation(k,s):
    assert s in SEEDS and k in (*CELLS,SIX)
    if k=='j797raw92' and CARDS[SEEDS.index(s)]==1:
        return NATIVE
    return k


def metadata(key):
    return Path('apexGrid97'+CELLS[key]+'.json')


def endpoint(root,key):
    assert key in CELLS
    dest=root/'apexGrid97'/key/'model_92000.pt'
    assert dest.resolve()==root.resolve()/'apexGrid97'/key/dest.name
    return dest


def spec(key,actor,sha):
    name=label(CELLS[key])
    out={k:v.clone() for k,v in actor.items()}
    sigma=out[STD]
    assert sigma.shape==(8,) and torch.isfinite(sigma).all() and (sigma>0).all()
    sigma.mul_(FACTOR[CELLS[key]])
    return dict(diagnostic=dict(key=key,name=name,source=sha,multiplier=FACTOR[CELLS[key]]),actor_state_dict=out)


def stamp(key):
    m=CELLS[key]
    plan='APEX_GRID_CN.md'
    assert all(digest(HERE/k)==v for k,v in PLANS.items())
    assert digest(HERE/plan)==PLANS[plan] and digest(HERE/'evaluate.py')==EVAL
    return dict(collector=digest(Path(original.__file__)),design=PLANS[plan],base=EVAL,
                program=digest(Path(__file__)),seeds=list(SEEDS),stage=m)


def make(root,m,save):
    torch.manual_seed(979246)
    key='j797'+m+'92'
    diag=stamp(key)
    lib=original
    name=label(m)
    path,train=lib.source(root,name)
    assert train['age']==92000 and train['entropy_on']==4000 and not train['entropy_off']
    assert digest(path)==train['sha']
    assert train['dataset']==SOURCE
    assert train==json.loads((HERE/'sevenPoint92.json').read_bytes())['training'][NATIVE]
    assert train==json.loads(previous.metadata(SIX).read_bytes())['train']
    assert train['parent']==json.loads((HERE/original.bags.names(SOURCE,88)[0]).read_bytes())['actor']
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
                if m=='raw':
                    f.write(path.read_bytes())
                else:
                    torch.save(expect,f)
        stored=load(dest)
        if m=='raw':
            assert digest(dest)==train['sha']
            validate(dict(diagnostic=expect['diagnostic'],actor_state_dict=stored['actor_state_dict']),expect)
        else:
            validate(stored,expect)
        aug=stored['actor_state_dict']
        a,u=behavior(policy,x,actor)
        b,v=behavior(policy,x,aug)
        assert identical(u,v) and a['mean']==b['mean'] and identical(actor[STD]*FACTOR[m],aug[STD])
    result=dict(**expect['diagnostic'],sha=digest(dest),gpu=[1]*5)
    probe=dict(native=a,changed=b,sigma=actor[STD].tolist(),donated=aug[STD].tolist())
    return dict(**diag,models={key:result},n=len(x),inputs=src,probe={key:probe},train=train)


def job(root,host,key,seed,g):
    assert host=='original' and seed in BANKS and g==1 and key in CELLS and evaluation(key,seed)==key
    f=metadata(key)
    d=json.loads(f.read_bytes())
    for k,v in stamp(key).items():
        assert d[k]==v
    assert list(d['models'])==[key] and d['train']['dataset']==SOURCE
    y=d['models'][key]
    path=endpoint(root,key)
    raw=load(path)
    if CELLS[key]=='raw':
        assert y['sha']==digest(path)==d['train']['sha'] and y['gpu']==[1]*5
    else:
        assert y==dict(**raw['diagnostic'],sha=digest(path),gpu=[1]*5)
    assert (y['key'],y['name'],y['source'],y['multiplier'])==(key,label(CELLS[key]),d['train']['sha'],FACTOR[CELLS[key]])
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
