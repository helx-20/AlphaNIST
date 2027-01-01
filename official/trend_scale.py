"""Freeze the three successors of W113 at half inference noise, with unchanged actor means."""
from pathlib import Path
import json
import sys
import torch
from bend_scale import (digest, load, STD, SEEDS, BANKS, CARDS, EVAL, HERE, original,
                        inputs, BASE, network, behavior, validate, identical)

SOURCE={114:'6abf1ff55bee19655bfeb970566c7738e8efae0e58c16decec73cb490bff2f75',
        115:'85fe6b352de787cc7bcf96ae6639186bd5f9798f44988a266e8271bcec92058a',
        116:'f61d606c9544d15260aada82be35f9b836f12277463c82359156171e578c9c2e'}
FACTORS={'trendfive'+str(k):.5 for k in SOURCE}
RECORD='d8943ab5cc47a35e60930973c87c9155ab7a533fa98cce376fc93d9ce0a70ffa'


def metadata(name):
    assert name in FACTORS
    return Path(name+'.json')


def endpoint(root,name):
    assert name in FACTORS
    dest=root/'trend137'/name/('model_'+name[-3:]+'000.pt')
    assert dest.resolve()==root.resolve()/'trend137'/name/dest.name
    return dest


def stamp(name):
    assert name in FACTORS
    age=int(name[-3:])
    key=original.key(112,'bendw',age)
    f=HERE/'BendwGrowplainS94U4000.json'
    assert digest(f)==RECORD and digest(HERE/'evaluate.py')==EVAL
    z=json.loads(f.read_bytes())
    assert z['model']['sha']==SOURCE[116] and z['solver_faults']==0 and z['age']==116000
    assert [original.device(key,s) for s in SEEDS]==CARDS==[0,0,1,0,1]
    return dict(program=digest(Path(__file__)),start=RECORD,name=name,gpu=CARDS,seeds=list(SEEDS),
                original=key,source=SOURCE[age],multiplier=FACTORS[name],evaluation=EVAL)


def make(root,name,create=False):
    torch.manual_seed(137001)
    header=stamp(name)
    age=int(name[-3:])
    path,training=original.source(root,header['original'])
    assert training['age']==age*1000 and digest(path)==training['sha']==header['source']
    if age<116:
        ref=json.loads((HERE/f'bendPoint{age}.json').read_bytes())
        assert training==ref['training'][header['original']]
    x, sets, src = inputs(root, BASE)
    x = x[sets['uniform']]
    assert len(x) == 9600
    model = network(x)
    actor = load(path)['actor_state_dict']
    mult = FACTORS[name]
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
    key=stamp(name)['original']
    assert host == 'original' and seed in BANKS and gpu == original.device(key, seed)
    f = metadata(name)
    d = json.loads(f.read_bytes())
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
