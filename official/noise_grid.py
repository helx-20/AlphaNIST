"""Construct actor-only inference variants from two pinned live-entropy checkpoints."""
from pathlib import Path
import json
import sys

import torch
from actor_audit import inputs,network
from five_banks import BANKS,BASE
from fixed_five import SEEDS
from noise_cross import behavior,validate
from policy_probe import STD,identical
from state_risk import digest,load
from mean_only import use_mean

NAMES={'r':'s84plain84','o':'a85ppo84'}
PINS={'r':'717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa',
      'o':'86783a73b0a2e61d3a628b62c7a7300a504fa54575cc90d7181d43087e5af572'}
CARDS={'r':[0,0,1,0,1],'o':[0,1,0,1,0]}
GRID=tuple(range(6))
FILE=Path('noiseGrid78.json')
HERE=Path(__file__).resolve().parent
EVAL='310fa6c92500076645eccd835138dd66ad4358b98ee0e55330ac05e3bc0e3502'


def key(m,i):
    assert m in NAMES and type(i) is int and i in GRID
    return NAMES[m] if i==5 else f'g78{m}{i}'


CELLS={key(m,i):(m,i) for m in NAMES for i in GRID[:-1]}


def sources(root):
    from steady_source import source as r
    from stride_source import source as o
    out={}
    for m,fn in [('r',r),('o',o)]:
        path,row=fn(root,NAMES[m])
        assert row['sha']==PINS[m]==digest(path) and path.name=='model_84000.pt'
        assert row['entropy_on']==(4000 if m=='r' else 3000) and not row['entropy_off']
        assert row['age']==84000
        out[m]=(path,row)
    return out


def build(k,state):
    m,i=CELLS[k]
    s=state[STD]
    assert s.shape==(8,) and torch.isfinite(s).all() and (s>0).all()
    # A mean-only policy never constructs a zero-scale Normal. It discards the
    # native draw inside the actor hook so all RNG streams advance as before.
    actor={n:v.clone() for n,v in state.items()}
    if i:
        actor[STD]=s*(i/5)
    assert (actor[STD]>0).all()
    return dict(diagnostic=dict(key=k,source=PINS[m],multiplier=i/5,mean_only=i==0),
                actor_state_dict=actor)


def checkpoint(root,k):
    assert k in CELLS
    p=root/'noiseGrid78'/k/'model_84000.pt'
    assert p.resolve()==root.resolve()/'noiseGrid78'/k/p.name
    return p


def make(root,save,orig=None):
    assert digest(HERE/'evaluate.py')==EVAL
    if orig is None:
        orig=sources(root)
    torch.manual_seed(75156)
    obs,sets,src=inputs(root,BASE)
    obs=obs[sets['uniform']]
    assert len(obs)==9600
    net=network(obs)
    jobs={}
    probe={}
    with torch.inference_mode():
        for m,(path,d) in orig.items():
            actor=load(path)['actor_state_dict']
            native,mu=behavior(net,obs,actor)
            probe[NAMES[m]]=native
            for i in GRID[:-1]:
                k=key(m,i)
                expected=build(k,actor)
                p=checkpoint(root,k)
                if save and not p.exists():
                    p.parent.mkdir(parents=True,exist_ok=True)
                    with p.open('xb') as stream:
                        torch.save(expected,stream)
                data=load(p)
                validate(data,expected)
                y=data['actor_state_dict']
                q,mu2=behavior(net,obs,y)
                assert q['mean']==native['mean'] and identical(mu2,mu)
                assert identical(y[STD],actor[STD]*(i/5 if i else 1))
                if i==0:
                    hook=net.register_forward_hook(use_mean,with_kwargs=True)
                    pieces=[]
                    try:
                        for block in obs.split(512):
                            val=net(block,stochastic_output=True)
                            assert identical(val,net.output_mean)
                            pieces.append(val.clone())
                    finally:
                        hook.remove()
                    assert identical(torch.cat(pieces),mu)
                    q=dict(mean=q['mean'],discarded=q['raw'],std=q['std'])
                jobs[k]=dict(**expected['diagnostic'],sha=digest(p),gpu=CARDS[m])
                probe[k]=dict(q,action_std_before_cap=(y[STD]*(1 if i else 0)).tolist())
    assert len(set(t['sha'] for t in jobs.values())|set(PINS.values()))==12
    return dict(native=PINS,models=jobs,probe=probe,n=len(obs),inputs=src,
                base=EVAL,hook=digest(HERE/'mean_only.py'),seeds=list(SEEDS))


def job(root,host,k,seed,gpu):
    assert host=='original' and seed in BANKS
    m,i=CELLS[k]
    s=json.loads(FILE.read_bytes())
    assert s['native']==PINS and s['base']==EVAL==digest(HERE/'evaluate.py')
    assert s['hook']==digest(HERE/'mean_only.py') and s['seeds']==list(SEEDS)
    path=checkpoint(root,k)
    spec=load(path)['diagnostic']
    assert spec==dict(key=k,source=PINS[m],multiplier=i/5,mean_only=i==0)
    sha=digest(path)
    assert s['models'][k]==dict(**spec,sha=sha,gpu=CARDS[m])
    assert gpu==CARDS[m][SEEDS.index(seed)]
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(k+x)).exists() for x in ('.json','-summary.json'))
    return folder,path,sha,digest(FILE),BANKS[seed]


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==6:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5])))
    else:
        assert len(sys.argv)==3 and sys.argv[2] in ('create','check')
        print(json.dumps(make(root,sys.argv[2]=='create'),indent=2,allow_nan=False))
