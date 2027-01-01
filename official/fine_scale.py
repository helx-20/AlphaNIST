"""Compare 0.40 and 0.45 inference noise on the same 113k policy on the original simulator, fixed banks and lane order."""
from pathlib import Path
import json
import sys
import torch
from bend_scale import (digest, load, STD, SEEDS, BANKS, CARDS, EVAL, HERE, original,
                        inputs, BASE, network, behavior, validate, identical)

KEY = 'b116bendw113'
ORIGINAL = 'f8e2dbdf717b83c3d914daa2a2b1cc534670df9e1776dd260d346f1140b97fd5'
RECORD = 'eae231b42647b0276a4104cba56aab4997afd248c0fb699d5404356424373596'
FACTORS = {'finefour113': .4, 'finehalf113': .45}


def metadata(name):
    assert name in FACTORS
    return Path(name + '.json')


def endpoint(root, name):
    assert name in FACTORS
    dest = root/'fine139'/name/'model_113000.pt'
    assert dest.resolve() == root.resolve()/'fine139'/name/dest.name
    return dest


def stamp(name):
    assert digest(HERE/'bendPoint113.json') == RECORD
    assert digest(HERE/'evaluate.py') == EVAL
    report = json.loads((HERE/'bendPoint113.json').read_bytes())
    assert report['totals'][KEY]['success'] == 101833 and report['totals'][KEY]['sha'] == ORIGINAL
    assert [r['logs'][KEY]['gpu'] for r in report['records']] == CARDS
    assert [original.device(KEY, s) for s in SEEDS] == CARDS == [0,0,1,0,1]
    return dict(program=digest(Path(__file__)), start=RECORD, name=name, gpu=CARDS, seeds=list(SEEDS),
                original=KEY, source=ORIGINAL, multiplier=FACTORS[name], evaluation=EVAL)


def make(root, name, create=False):
    torch.manual_seed(139001)
    header = stamp(name)
    path, training = original.source(root, KEY)
    assert training['age'] == 113000 and digest(path) == training['sha'] == ORIGINAL
    assert training == json.loads((HERE/'bendPoint113.json').read_bytes())['training'][KEY]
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
    assert host == 'original' and seed in BANKS and gpu == original.device(KEY, seed)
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
