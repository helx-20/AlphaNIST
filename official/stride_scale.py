"""A fixed 0.6 multiplier on the official open-entropy trajectory, without changing training."""
import json,sys
from pathlib import Path
import torch
from actor_audit import inputs,network
from five_banks import BANKS,BASE
from fixed_five import SEEDS
from noise_cross import behavior,validate
from noise_grid import EVAL
from policy_probe import STD,identical
from state_risk import digest,load
import stride_source

HERE=Path(__file__).resolve().parent
AGES=(84,88,92,96)
MULT=.6
CARDS=(0,1,0,1,0)


def key(age,scaled=True):
    assert type(age) is int and age in AGES and type(scaled) is bool
    if not scaled:
        return f'a{age+1}ppo{age}'
    return 'g78o3' if age==84 else f'd71o{age}'


def filename(age):
    assert type(age) is int and age in AGES[1:]
    return Path(f'strideScale{age}.json')


def path(root,age):
    assert age in AGES[1:]
    p=root/'strideScale71'/key(age)/f'model_{age}000.pt'
    assert p.resolve()==root.resolve()/'strideScale71'/key(age)/p.name
    return p


def spec(state,sha,age):
    assert age in AGES[1:]
    s=state[STD]
    assert s.shape==(8,) and s.isfinite().all() and (s>0).all()
    a={k:x.clone() for k,x in state.items()}
    a[STD]=s*MULT
    assert (a[STD]>0).all()
    return dict(diagnostic=dict(key=key(age),name=key(age,False),source=sha,multiplier=MULT),actor_state_dict=a)


def make(root,age,save,base=None):
    assert age in AGES[1:] and type(save) is bool
    torch.manual_seed(75156)
    source,train=stride_source.source(root,key(age,False)) if base is None else base
    assert source.name==f'model_{age}000.pt' and train['age']==age*1000
    assert train['entropy_on']==3000 and train['entropy_off']==0
    assert train['sha']==digest(source) and digest(HERE/'evaluate.py')==EVAL
    obs,sets,files=inputs(root,BASE)
    x=obs[sets['uniform']]
    assert len(x)==9600
    net=network(x)
    actor=load(source)['actor_state_dict']
    dest=path(root,age)
    with torch.inference_mode():
        expected=spec(actor,train['sha'],age)
        if save and not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open('xb') as f:
                torch.save(expected,f)
        saved=load(dest)
        validate(saved,expected)
        new=saved['actor_state_dict']
        p,u=behavior(net,x,actor)
        q,v=behavior(net,x,new)
        assert identical(u,v) and p['mean']==q['mean'] and identical(actor[STD]*MULT,new[STD])
    return dict(**expected['diagnostic'],age=age,sha=digest(dest),program=digest(Path(__file__)),
                log=train['log'],base=EVAL,gpu=list(CARDS),seeds=list(SEEDS),n=len(x),inputs=files,
                probe=dict(native=p,changed=q,sigma=actor[STD].tolist(),scaled=new[STD].tolist()))


def job(root,host,name,seed,gpu):
    assert host=='original' and gpu==CARDS[SEEDS.index(seed)]
    age={key(a):a for a in AGES[1:]}[name]
    f=filename(age)
    d=json.loads(f.read_bytes())
    assert d['age']==age and d['base']==EVAL and d['program']==digest(Path(__file__))
    assert d['gpu']==list(CARDS) and d['seeds']==list(SEEDS)
    assert (d['multiplier'],d['key'],d['name'])==(MULT,name,key(age,False))
    p=path(root,age)
    assert digest(p)==d['sha']!=d['source']
    assert load(p)['diagnostic']=={k:d[k] for k in ('key','source','multiplier','name')}
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(name+ext)).exists() for ext in ('.json','-summary.json'))
    return folder,p,d['sha'],digest(f),BANKS[seed]


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==6:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5])))
    else:
        assert len(sys.argv)==4 and sys.argv[3] in ('create','check')
        print(json.dumps(make(root,int(sys.argv[2]),sys.argv[3]=='create'),indent=2,allow_nan=False))
