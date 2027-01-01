"""Export larger original-simulator pools with matched per-update row budgets. Validate the full training file before selecting the actor."""
from pathlib import Path
import sys
import re
import json
import torch
from bend_scale import (digest, load, STD, SEEDS, BANKS, CARDS, EVAL, HERE,
                        inputs, BASE, network, behavior, validate, identical)
from fine_scale import KEY, RECORD, ORIGINAL

import native_scale as small
import ranked_scale as big
assert not set(small.ARMS)&set(big.ARMS)
ARMS={**small.ARMS,**big.ARMS}
AGES=(115,120)
SCALE={'f':.4}
CELLS={'forty'+v+p+str(a):(v,p,a) for v in ARMS for p in SCALE for a in AGES}
assert len(CELLS)==16 and CARDS==[0,0,1,0,1]


def parent(name):
    v,p,a=CELLS[name]
    module,label=(small,'native') if v in small.ARMS else (big,'wide')
    k=label+v+'n'+str(a)
    assert module.CELLS[k]==(v,'n',a)
    assert module.ORIGINAL==ORIGINAL and module.FULL==small.FULL and module.CATALOG==small.CATALOG
    return module,k


def receipt(name):
    m,k=parent(name)
    return m.receipt(k)


def certify(name,r):
    m,k=parent(name)
    return m.certify(k,r)


def metadata(name):
    assert name in CELLS
    return Path(name+'.json')


def endpoint(root,name):
    v,p,a=CELLS[name]
    path=root/'forty140'/name/f'model_{1000*a}.pt'
    assert path.resolve()==root.resolve()/'forty140'/name/path.name
    return path


def stamp(name):
    v,p,a=CELLS[name]
    f=receipt(name)
    assert digest(f)==digest(HERE/f.name)
    r=json.loads(f.read_bytes())
    c=certify(name,r)
    assert digest(HERE/'bendPoint113.json')==RECORD and digest(HERE/'evaluate.py')==EVAL
    return dict(program=digest(Path(__file__)),helper=digest(Path(parent(name)[0].__file__)),origin=RECORD,source=c['sha'],proof=digest(f),
                at=c['iteration'],arm=v,name=name,gpu=CARDS,seeds=list(SEEDS),
                multiplier=SCALE[p],evaluation=EVAL)


def source(root,name):
    header=stamp(name)
    r=json.loads(receipt(name).read_bytes())
    c=certify(name,r)
    m=root/'clean132'/'models'/(c['sha']+'.pt')
    assert digest(m)==header['source']
    state=load(m)
    assert state['iter']==c['iteration']
    for key in ('actor_state_dict','critic_state_dict'):
        assert int(state[key]['obs_normalizer.count'])==24117379072+r['steps']
        assert all(torch.isfinite(y).all() for y in state[key].values())
    opt=state['optimizer_state_dict']
    assert [int(x['step']) for x in opt['state'].values()]==[c['adam']]*45
    assert [g['lr'] for g in opt['param_groups']]==[c['lr']]
    return state['actor_state_dict'],header,r


def make(root,name,create=False):
    torch.manual_seed(140261)
    actor, header, training=source(root,name)
    mult=header['multiplier']
    x, sets, src=inputs(root, BASE)
    x=x[sets['uniform']]
    assert len(x)==9600
    model=network(x)
    dest = endpoint(root, name)
    with torch.inference_mode():
        state = {k:v.clone() for k,v in actor.items()}
        state[STD].mul_(mult)
        assert state[STD].shape == (8,) and torch.isfinite(state[STD]).all() and (state[STD]>0).all()
        expect = dict(diagnostic=header, actor_state_dict=state)
        if create and not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open('xb') as f:
                torch.save(expect, f)
        stored = load(dest)
        validate(stored, expect)
        a, u = behavior(model, x, actor)
        b, v = behavior(model, x, stored['actor_state_dict'])
        assert identical(u, v) and a['mean'] == b['mean']
        assert identical(actor[STD]*mult, stored['actor_state_dict'][STD])
    return dict(**header, sha=digest(dest), inputs=src, n=len(x), train=training,
                before=a, after=b, sigma=actor[STD].tolist(), changed=state[STD].tolist())


def job(root, host, name, seed, gpu):
    assert host == 'original' and seed in BANKS and gpu == CARDS[list(SEEDS).index(seed)]
    f = metadata(name)
    d = json.loads(f.read_bytes())
    assert digest(f)==digest(HERE/f.name)
    header = stamp(name)
    assert all(d[k] == v for k,v in header.items())
    path = endpoint(root, name)
    assert digest(path) == d['sha']
    model = load(path)
    assert model['diagnostic'] == header
    assert model['actor_state_dict'][STD].tolist() == d['changed']
    folder = root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt') == BANKS[seed]
    assert not any((folder/(name+t)).exists() for t in ('.json','-summary.json'))
    return folder, path, d['sha'], digest(f), BANKS[seed]


if __name__ == '__main__':
    torch.set_num_threads(2)
    root = Path(sys.argv[1])
    if len(sys.argv) == 6:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5])))
    else:
        assert len(sys.argv) == 4 and sys.argv[3] in ('create','check')
        print(json.dumps(make(root,sys.argv[2],sys.argv[3]=='create'),indent=2,allow_nan=False))
